#!/usr/bin/env python3
"""Unit tests for retry/backoff logic in tools/health_check.py."""

import socket
import sys
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import health_check


class TestRetryOnTransient:
    """Tests for the retry_on_transient decorator."""

    def test_succeeds_on_first_attempt(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def always_ok():
            nonlocal call_count
            call_count += 1
            return "OK", "success", 1.0

        result = always_ok()
        assert result == ("OK", "success", 1.0)
        assert call_count == 1

    def test_retries_on_socket_timeout(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def fails_twice_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise socket.timeout("timed out")
            return "OK", "recovered", 1.0

        result = fails_twice_then_ok()
        assert result == ("OK", "recovered", 1.0)
        assert call_count == 3

    def test_retries_on_oserror(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def fails_once_with_oserror():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise OSError("temporary IO failure")
            return "OK", "recovered", 1.0

        result = fails_once_with_oserror()
        assert result == ("OK", "recovered", 1.0)
        assert call_count == 2

    def test_retries_on_connection_error(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def fails_with_conn_error():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ConnectionError("connection reset")
            return "OK", "recovered", 1.0

        result = fails_with_conn_error()
        assert result == ("OK", "recovered", 1.0)
        assert call_count == 2

    def test_returns_critical_after_max_retries_exhausted(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise socket.timeout("persistent timeout")

        result = always_fails()
        assert result[0] == "CRITICAL"
        assert "Failed after 3 retries" in result[1]
        assert "persistent timeout" in result[1]
        assert call_count == 3

    def test_exponential_backoff_timing(self):
        call_count = 0
        timestamps = []

        @health_check.retry_on_transient(max_retries=3, base_delay=0.05)
        def record_times():
            nonlocal call_count
            timestamps.append(time.time())
            call_count += 1
            raise OSError("fail")

        record_times()
        assert call_count == 3
        delay_1 = timestamps[1] - timestamps[0]
        delay_2 = timestamps[2] - timestamps[1]
        assert delay_1 >= 0.04
        assert delay_2 >= 0.08

    def test_non_transient_exception_not_retried(self):
        call_count = 0

        @health_check.retry_on_transient(max_retries=3, base_delay=0.01)
        def raises_value_error():
            nonlocal call_count
            call_count += 1
            raise ValueError("not transient")

        with pytest.raises(ValueError, match="not transient"):
            raises_value_error()
        assert call_count == 1


class TestCheckTcpPortWithRetry:
    """Tests for check_tcp_port with retry behavior."""

    @patch("health_check.socket.create_connection")
    def test_successful_connection(self, mock_conn):
        mock_sock = MagicMock()
        mock_conn.return_value = mock_sock

        status, detail, latency = health_check.check_tcp_port("localhost", 8080, 5)
        assert status == "OK"
        assert "Connected" in detail
        mock_sock.close.assert_called_once()

    @patch("health_check.socket.create_connection")
    def test_retries_on_timeout_then_succeeds(self, mock_conn):
        mock_sock = MagicMock()
        mock_conn.side_effect = [
            socket.timeout("timed out"),
            mock_sock,
        ]

        status, detail, latency = health_check.check_tcp_port("localhost", 8080, 5)
        assert status == "OK"
        assert mock_conn.call_count == 2

    @patch("health_check.socket.create_connection")
    def test_fails_after_all_retries_exhausted(self, mock_conn):
        mock_conn.side_effect = socket.timeout("persistent timeout")

        status, detail, _ = health_check.check_tcp_port("localhost", 8080, 5)
        assert status == "CRITICAL"
        assert "Failed after" in detail
        assert mock_conn.call_count == 3


class TestCheckHttpServiceWithRetry:
    """Tests for check_http_service with retry behavior."""

    @patch("http.client.HTTPConnection")
    def test_successful_http_check(self, mock_http_class):
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"OK"
        mock_conn.getresponse.return_value = mock_resp
        mock_http_class.return_value = mock_conn

        status, detail, code = health_check.check_http_service("localhost", 8080, "/health", 5)
        assert status == "OK"
        assert code == 200

    @patch("http.client.HTTPConnection")
    def test_retries_on_connection_error(self, mock_http_class):
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"OK"
        mock_conn.request.side_effect = [
            ConnectionError("reset"),
            None,
        ]
        mock_conn.getresponse.return_value = mock_resp
        mock_http_class.return_value = mock_conn

        status, detail, code = health_check.check_http_service("localhost", 8080, "/health", 5)
        assert status == "OK"
        assert mock_conn.request.call_count == 2


class TestCheckLoadAverageWithRetry:
    """Tests for check_load_average with retry behavior."""

    @patch("builtins.open")
    def test_retries_on_oserror(self, mock_open):
        mock_open.side_effect = [
            OSError("device busy"),
            MagicMock(__enter__=MagicMock(return_value=MagicMock(
                read=MagicMock(return_value="0.5 0.3 0.1 1/200 12345")
            )), __exit__=MagicMock(return_value=False)),
        ]

        status, detail, _ = health_check.check_load_average()
        assert status == "OK"


class TestCheckMemoryUsageWithRetry:
    """Tests for check_memory_usage with retry behavior."""

    @patch("builtins.open")
    def test_retries_on_oserror(self, mock_open):
        meminfo_content = "MemTotal:       16000000 kB\nMemAvailable:    8000000 kB\n"
        mock_file = MagicMock()
        mock_file.__enter__ = MagicMock(return_value=meminfo_content.splitlines(True).__iter__())
        mock_file.__exit__ = MagicMock(return_value=False)

        mock_open.side_effect = [
            OSError("temporary failure"),
            mock_file,
        ]

        status, detail, _ = health_check.check_memory_usage()
        assert status == "OK"


class TestCheckDiskUsageWithRetry:
    """Tests for check_disk_usage with retry behavior."""

    @patch("health_check.os.statvfs")
    def test_retries_on_oserror(self, mock_statvfs):
        mock_stat = MagicMock()
        mock_stat.f_frsize = 4096
        mock_stat.f_blocks = 1000000
        mock_stat.f_bavail = 800000

        mock_statvfs.side_effect = [
            OSError("device busy"),
            mock_stat,
        ]

        status, detail, pct = health_check.check_disk_usage("/")
        assert status == "OK"
        assert mock_statvfs.call_count == 2


class TestPreservesResultFormat:
    """Verify that the retry decorator preserves the (status, detail, value) tuple format."""

    @patch("health_check.socket.create_connection")
    def test_tcp_port_returns_tuple_on_failure(self, mock_conn):
        mock_conn.side_effect = socket.timeout("timeout")

        result = health_check.check_tcp_port("localhost", 9999, 1)
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert result[0] == "CRITICAL"
        assert isinstance(result[1], str)
        assert result[2] == 0
