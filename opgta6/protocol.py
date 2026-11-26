"""rpbridge local protocol (Python side).

Must match rpbridge's include/rpb_protocol.h exactly. All integers are little-endian.
All timestamps are time.monotonic_ns() (mach_absolute_time on macOS,
the same clock as clock_gettime_nsec_np(CLOCK_UPTIME_RAW) on the C side).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

PROTOCOL_VERSION = 1

# ---------------- Shared-memory frame ring ----------------
SHM_DEFAULT_NAME = "rpb_frames"  # "/rpb_frames" on the C side
SHM_MAGIC = 0x46425052  # b"RPBF"
SHM_HEADER_SIZE = 128
SHM_SLOT_HEADER_SIZE = 64
SHM_DEFAULT_SLOTS = 4
SHM_DEFAULT_MAX_W = 1920
SHM_DEFAULT_MAX_H = 1080
SHM_FLAG_WRITER_ALIVE = 1

FMT_NV12 = 1
FMT_BGR24 = 2
SLOT_FLAG_DUPLICATE = 1  # same content as the previous frame (a 30 fps game streamed at 60 fps)

# magic, version, header_size, slot_count, slot_stride, max_w, max_h, writer_pid, flags,
# latest_seq, writer_heartbeat_ns, source[16], reserved[64]
SHM_HEADER_FMT = "<IHHIIIIII QQ 16s 64x"
SHM_HEADER = struct.Struct(SHM_HEADER_FMT)
SHM_OFF_LATEST_SEQ = 32
SHM_OFF_HEARTBEAT = 40
SHM_OFF_FLAGS = 28

# seq, t_capture_ns, t_source_ns, width, height, format, stride_y, stride_uv,
# data_size, frame_index, flags, reserved[8]
SHM_SLOT_FMT = "<QQQ IIIIIIII 8x"
SHM_SLOT = struct.Struct(SHM_SLOT_FMT)

assert SHM_HEADER.size == SHM_HEADER_SIZE
assert SHM_SLOT.size == SHM_SLOT_HEADER_SIZE


def shm_slot_stride(max_w: int, max_h: int) -> int:
    """Size of one slot: 64-byte header + the largest BGR24 image, aligned to 4096."""
    raw = SHM_SLOT_HEADER_SIZE + max_w * max_h * 3
    return (raw + 4095) // 4096 * 4096


def shm_total_size(max_w: int, max_h: int, slots: int) -> int:
    return SHM_HEADER_SIZE + slots * shm_slot_stride(max_w, max_h)


# ---------------- UDP ----------------
DEFAULT_HOST = "127.0.0.1"
CMD_PORT = 47001
TELEM_PORT = 47002
CMD_MAGIC = 0x43425052  # b"RPBC"
TELEM_MAGIC = 0x54425052  # b"RPBT"

CMD_AUTOPILOT = 1 << 0  # send this packet's values to the console
CMD_ESTOP = 1 << 1  # emergency stop

TEL_SESSION = 1 << 0
TEL_GAMEPAD = 1 << 1
TEL_OVERRIDE = 1 << 2
TEL_WATCHDOG = 1 << 3
TEL_AP_OUTPUT = 1 << 4
TEL_ESTOP = 1 << 5
TEL_GAS_OVERRIDE = 1 << 6  # the human presses only R2, merged into the autopilot command (not a takeover; on by default in the bridge)

WATCHDOG_MS = 100
OVERRIDE_HOLD_MS = 500

# Human takeover thresholds (same as the C-side arbitration rule)
OVERRIDE_STICK_X = 8192
OVERRIDE_STICK_Y = 16384
OVERRIDE_TRIGGER = 30

CMD_FMT = "<IHHIQ I hhhh BB H"
CMD = struct.Struct(CMD_FMT)
PAD_FMT = "IhhhhBBH"
TELEM_FMT = "<IHHIQ II " + PAD_FMT + " " + PAD_FMT + " IQ HHHH"
TELEM = struct.Struct(TELEM_FMT)
assert CMD.size == 36
assert TELEM.size == 80

# ChiakiControllerButton (lib/include/chiaki/controller.h)
BTN_CROSS = 1 << 0
BTN_CIRCLE = 1 << 1  # MOON in chiaki
BTN_SQUARE = 1 << 2  # BOX in chiaki
BTN_TRIANGLE = 1 << 3  # PYRAMID in chiaki
BTN_DPAD_LEFT = 1 << 4
BTN_DPAD_RIGHT = 1 << 5
BTN_DPAD_UP = 1 << 6
BTN_DPAD_DOWN = 1 << 7
BTN_L1 = 1 << 8
BTN_R1 = 1 << 9
BTN_L3 = 1 << 10
BTN_R3 = 1 << 11
BTN_OPTIONS = 1 << 12
BTN_SHARE = 1 << 13
BTN_TOUCHPAD = 1 << 14
BTN_PS = 1 << 15

STICK_MAX = 32767


def stick_from_float(v: float) -> int:
    """[-1, 1] -> int16 (negative = left/up)."""
    v = max(-1.0, min(1.0, float(v)))
    return int(round(v * STICK_MAX))


def trigger_from_float(v: float) -> int:
    """[0, 1] -> 0..255."""
    v = max(0.0, min(1.0, float(v)))
    return int(round(v * 255))


@dataclass
class Pad:
    """One controller state (matches rpb_pad_t)."""

    buttons: int = 0
    lx: int = 0
    ly: int = 0
    rx: int = 0
    ry: int = 0
    l2: int = 0
    r2: int = 0

    def is_neutral(self) -> bool:
        return not (self.buttons or self.lx or self.ly or self.rx or self.ry or self.l2 or self.r2)

    def human_active(self) -> bool:
        """True if the state exceeds the human takeover thresholds."""
        return (
            abs(self.lx) > OVERRIDE_STICK_X
            or abs(self.ly) > OVERRIDE_STICK_Y
            or abs(self.rx) > OVERRIDE_STICK_X
            or abs(self.ry) > OVERRIDE_STICK_X
            or self.l2 > OVERRIDE_TRIGGER
            or self.r2 > OVERRIDE_TRIGGER
            or self.buttons != 0
        )

    def as_tuple(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (self.buttons, self.lx, self.ly, self.rx, self.ry, self.l2, self.r2, 0)


@dataclass
class Command:
    seq: int
    t_send_ns: int
    flags: int
    pad: Pad


@dataclass
class Telemetry:
    flags: int
    seq: int
    t_ns: int
    last_cmd_seq: int
    last_cmd_age_us: int
    human: Pad
    output: Pad
    frames_decoded: int
    last_frame_t_ns: int
    video_width: int
    video_height: int
    decode_fps: float

    @property
    def session(self) -> bool:
        return bool(self.flags & TEL_SESSION)

    @property
    def override(self) -> bool:
        return bool(self.flags & TEL_OVERRIDE)

    @property
    def gamepad(self) -> bool:
        return bool(self.flags & TEL_GAMEPAD)

    @property
    def ap_output(self) -> bool:
        return bool(self.flags & TEL_AP_OUTPUT)

    @property
    def gas_override(self) -> bool:
        return bool(self.flags & TEL_GAS_OVERRIDE)


def pack_command(seq: int, t_send_ns: int, flags: int, pad: Pad) -> bytes:
    return CMD.pack(
        CMD_MAGIC, PROTOCOL_VERSION, flags & 0xFFFF, seq & 0xFFFFFFFF, t_send_ns,
        pad.buttons & 0xFFFFFFFF, pad.lx, pad.ly, pad.rx, pad.ry, pad.l2, pad.r2, 0,
    )


def unpack_command(data: bytes) -> Command | None:
    if len(data) != CMD.size:
        return None
    magic, ver, flags, seq, t_send, buttons, lx, ly, rx, ry, l2, r2, _ = CMD.unpack(data)
    if magic != CMD_MAGIC or ver != PROTOCOL_VERSION:
        return None
    return Command(seq, t_send, flags, Pad(buttons, lx, ly, rx, ry, l2, r2))


def pack_telemetry(t: Telemetry) -> bytes:
    return TELEM.pack(
        TELEM_MAGIC, PROTOCOL_VERSION, t.flags & 0xFFFF, t.seq & 0xFFFFFFFF, t.t_ns,
        t.last_cmd_seq & 0xFFFFFFFF, min(t.last_cmd_age_us, 0xFFFFFFFF),
        *t.human.as_tuple(), *t.output.as_tuple(),
        t.frames_decoded & 0xFFFFFFFF, t.last_frame_t_ns,
        t.video_width, t.video_height, int(round(t.decode_fps * 100)) & 0xFFFF, 0,
    )


def unpack_telemetry(data: bytes) -> Telemetry | None:
    if len(data) != TELEM.size:
        return None
    v = TELEM.unpack(data)
    if v[0] != TELEM_MAGIC or v[1] != PROTOCOL_VERSION:
        return None
    flags, seq, t_ns, last_seq, age_us = v[2], v[3], v[4], v[5], v[6]
    human = Pad(*v[7:14])
    output = Pad(*v[15:22])
    frames, last_frame_t, w, h, fps_x100 = v[23], v[24], v[25], v[26], v[27]
    return Telemetry(flags, seq, t_ns, last_seq, age_us, human, output, frames, last_frame_t, w, h, fps_x100 / 100.0)
