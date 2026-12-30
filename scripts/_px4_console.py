"""OWL2 PX4 1.12.3 台架检查。借用现有 MAVROS 连接，不直接打开飞控串口。"""
import re
import struct
import time
from queue import Empty, Queue


def shell_packet(message, seq, data, flags=6):
    """MAVLink 2 SERIAL_CONTROL (126)，设备 10 为 PX4 shell。"""
    if len(data) > 70:
        raise ValueError("PX4 命令过长")
    payload = struct.pack("<IHBBB70s", 0, 0, 10, flags, len(data), data).rstrip(b"\0")
    header = bytes([len(payload), 0, 0, seq, 255, 190, 126, 0, 0])
    crc = 0xffff
    for byte in header + payload + bytes([220]):
        tmp = byte ^ (crc & 255)
        tmp = (tmp ^ (tmp << 4)) & 255
        crc = (crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)
    words = (len(payload) + 7) // 8
    return message(framing_status=message.FRAMING_OK, magic=253, len=len(payload),
                   seq=seq, sysid=255, compid=190, msgid=126, checksum=crc,
                   payload64=list(struct.unpack("<%dQ" % words, payload.ljust(words * 8, b"\0"))))


class Console:
    def __init__(self):
        import rospy
        from mavros_msgs.msg import Mavlink
        self.ros = rospy
        self.message = Mavlink
        self.seq = 0
        self.replies = Queue()
        self.sub = rospy.Subscriber("/mavlink/from", Mavlink, self._receive, queue_size=400)
        self.pub = rospy.Publisher("/mavlink/to", Mavlink, queue_size=10)
        self.opened = False

    def _receive(self, msg):
        if (msg.msgid, msg.sysid, msg.compid) != (126, 1, 1) or not msg.payload64:
            return
        data = struct.pack("<%dQ" % len(msg.payload64), *msg.payload64).ljust(81, b"\0")
        if data[6] == 10 and data[7] & 1 and data[8] <= 70:
            self.replies.put(data[9:9 + data[8]])

    def _send(self, data, flags=6):
        packet = shell_packet(self.message, self.seq, data, flags)
        self.seq = (self.seq + 1) % 256
        packet.header.stamp = self.ros.Time.now()
        self.pub.publish(packet)

    def open(self):
        deadline = time.monotonic() + 5
        while not (self.pub.get_num_connections() and self.sub.get_num_connections()):
            if time.monotonic() > deadline:
                raise RuntimeError("MAVROS 的 /mavlink/from 或 /mavlink/to 未接通")
            time.sleep(.1)
        # 本机首帧有时仅打开控制台，只有握手允许重试。
        self.opened = True
        time.sleep(.2)
        try:
            self.read("", timeout=1.8)
        except RuntimeError:
            self.read("", timeout=2)

    def read(self, command, timeout=4):
        while not self.replies.empty():
            self.replies.get_nowait()
        self._send((command + "\n").encode("ascii"))
        deadline = time.monotonic() + timeout
        data = bytearray()
        while time.monotonic() < deadline:
            try:
                data.extend(self.replies.get(timeout=.1))
            except Empty:
                continue
            if b"nsh>" in data[-12:]:
                text = data.decode("utf8", "replace").replace("\r", "")
                text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
                if text.rstrip().endswith("nsh>"):
                    return text
        raise RuntimeError("PX4 控制台超时，检查 MAVROS 和其他控制台占用 %s (%d B)" %
                           (command or "握手", len(data)))

    def reboot_once(self):
        self._send(b"reboot\n")
        self.opened = False
        time.sleep(.3)

    def close(self):
        if self.opened:
            self._send(b"", flags=0)
            time.sleep(.15)
            self.opened = False
