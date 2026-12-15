"""
Optional USB-C serial bridge for M5Stack Fire V2.6 (CH9102 @ 115200 baud).

Sends stabilized EcoBin classification results (ACCEPT / REFUSE / UNCERTAIN)
to the ESP32 so it updates its 320x240 IPS screen colours, 10 side RGB LEDs,
and speaker—while keeping all web & test behaviour safe if no ESP32 is attached.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

try:
    import serial
    import serial.tools.list_ports

    PYSERIAL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional runtime dependency
    serial = None  # type: ignore[assignment]
    PYSERIAL_AVAILABLE = False


def list_serial_ports() -> List[Dict[str, str]]:
    """Return available COM/TTY ports with descriptions."""
    if not PYSERIAL_AVAILABLE:
        return []
    return [
        {"device": p.device, "description": p.description or ""}
        for p in serial.tools.list_ports.comports()
    ]


def find_default_esp32_port() -> Optional[str]:
    """Check ECOBIN_SERIAL_PORT or auto-detect a CH9102 / CP210x / M5Stack port."""
    env_port = os.environ.get("ECOBIN_SERIAL_PORT", "").strip()
    if env_port:
        return env_port

    ports = list_serial_ports()
    for hint in ("CH9102", "CH343", "CP210", "USB-Enhanced-SERIAL", "M5"):
        for p in ports:
            if hint.lower() in p["description"].lower():
                return p["device"]
    return None


def format_esp32_message(
    decision: str,
    top_class: str,
    confidence: float,
    correct_bin_label: str,
) -> str:
    """Format one single-line pipe-delimited command for ecobin_m5fire.ino."""
    clean_dec = str(decision or "UNCERTAIN").upper().replace("|", " ").strip()
    clean_cls = str(top_class or "-").replace("|", " ").strip()
    conf_pct = int(round(float(confidence) * 100.0))
    clean_bin = str(correct_bin_label or "Hold item closer").replace("|", " ").strip()
    return f"{clean_dec}|{clean_cls}|{conf_pct}|{clean_bin}\n"


class SerialBridge:
    """Thread-safe serial connection manager for M5Stack Fire V2.6."""

    def __init__(self, baudrate: int = 115200) -> None:
        self.baudrate = int(baudrate)
        self._lock = threading.Lock()
        self._ser: Any = None
        self._port: Optional[str] = None
        self._last_sent: Optional[str] = None
        self._last_error: Optional[str] = None
        self._latest_bin_mode: Optional[str] = None

    def connect(self, port: Optional[str] = None) -> bool:
        """Open a serial connection to the specified or auto-detected ESP32 port."""
        if not PYSERIAL_AVAILABLE:
            self._last_error = "pyserial is not installed."
            return False

        target = port or find_default_esp32_port()
        if not target:
            self._last_error = "No CH9102/ESP32 serial port detected."
            return False

        with self._lock:
            if self._ser is not None and getattr(self._ser, "is_open", False):
                if self._port == target:
                    return True
                self._close_unlocked()

            try:
                # Disable DTR/RTS toggling on open so ESP32 does not reset unexpectedly.
                ser = serial.Serial()
                ser.port = target
                ser.baudrate = self.baudrate
                ser.timeout = 0.05
                ser.write_timeout = 0.2
                ser.dtr = False
                ser.rts = False
                ser.open()
                self._ser = ser
                self._port = target
                self._last_error = None
                self._last_sent = None
                return True
            except Exception as exc:
                self._ser = None
                self._port = None
                self._last_error = str(exc)
                return False

    def _close_unlocked(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None
        self._port = None
        self._last_sent = None

    def disconnect(self) -> None:
        """Close the active serial connection."""
        with self._lock:
            self._close_unlocked()

    def _poll_incoming_unlocked(self) -> None:
        """Read any pending button commands (e.g. BIN:paper_bin) from the ESP32."""
        if self._ser is None or not getattr(self._ser, "is_open", False):
            return
        try:
            while getattr(self._ser, "in_waiting", 0) > 0:
                raw = self._ser.readline().decode("utf-8", errors="ignore").strip()
                if raw.startswith("BIN:"):
                    self._latest_bin_mode = raw[4:].strip()
        except Exception:
            pass

    def send_decision(
        self,
        decision: str,
        top_class: str,
        confidence: float,
        correct_bin_label: str,
        force: bool = False,
    ) -> bool:
        """Send a decision line to the ESP32, deduplicating unchanged states."""
        msg = format_esp32_message(decision, top_class, confidence, correct_bin_label)
        with self._lock:
            if self._ser is None or not getattr(self._ser, "is_open", False):
                return False

            self._poll_incoming_unlocked()
            # Avoid spamming identical frames so speaker tone only fires on state change.
            state_key = f"{decision.upper()}|{top_class}|{correct_bin_label}"
            if not force and state_key == self._last_sent:
                return True

            try:
                self._ser.write(msg.encode("utf-8"))
                self._ser.flush()
                self._last_sent = state_key
                self._last_error = None
                return True
            except Exception as exc:
                self._last_error = str(exc)
                self._close_unlocked()
                return False

    def status(self) -> Dict[str, Any]:
        """Return current connection state, available ports, and any pending ESP32 bin mode."""
        with self._lock:
            connected = bool(self._ser is not None and getattr(self._ser, "is_open", False))
            if connected:
                self._poll_incoming_unlocked()
            pending_mode = self._latest_bin_mode
            self._latest_bin_mode = None
            return {
                "pyserial_available": PYSERIAL_AVAILABLE,
                "connected": connected,
                "port": self._port,
                "baudrate": self.baudrate,
                "available_ports": list_serial_ports(),
                "error": self._last_error,
                "esp32_bin_mode": pending_mode,
            }
