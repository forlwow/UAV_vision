# -*- coding: utf-8 -*-
"""在电脑上只读测试 TFmini Plus 串口测距。"""

import argparse
import csv
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vb09.perception.tfmini_plus import (  # noqa: E402
    DEFAULT_BAUD, DEFAULT_LIMITS, DEFAULT_READ_TIMEOUT_S, TFminiPlusLimits, TFminiPlusParser,
)


def read_measurements(port, seconds, csv_file, limits=DEFAULT_LIMITS):
    parser = TFminiPlusParser(limits)
    writer = csv.writer(csv_file) if csv_file else None
    if writer:
        writer.writerow(("host_elapsed_s", "raw_distance_cm", "distance_m",
                         "strength", "temperature_c", "status"))

    start = last_report = time.monotonic()
    received_bytes = total = valid = since_report = 0
    latest = None
    try:
        while seconds is None or time.monotonic() - start < seconds:
            data = port.read(min(4096, port.in_waiting) or 1)
            now = time.monotonic()
            received_bytes += len(data)
            for sample in parser.feed(data):
                latest = sample
                total += 1
                since_report += 1
                distance = sample.distance_m
                valid += distance is not None
                if writer:
                    writer.writerow((f"{now - start:.3f}", sample.distance_cm, distance,
                                     sample.strength, sample.temperature_c, sample.status))

            interval = now - last_report
            if interval >= 1.0:
                rate = since_report / interval
                if latest is None:
                    print(f"最近 {interval:.1f} 秒无校验通过的帧，累计收到 {received_bytes} 字节，"
                          f"校验失败 {parser.checksum_errors} 次。", flush=True)
                else:
                    distance = latest.distance_m
                    reading = f"{distance:.2f} m" if distance is not None else latest.status
                    print(f"{reading} | 原始值 {latest.distance_cm} cm | 强度 {latest.strength} | "
                          f"芯片 {latest.temperature_c:.1f} °C | 收帧 {rate:.0f} Hz | "
                          f"累计校验失败 {parser.checksum_errors}", flush=True)
                if csv_file:
                    csv_file.flush()
                latest = None
                since_report = 0
                last_report = now
    except KeyboardInterrupt:
        print("\n已停止采集。")

    print(f"共收到 {received_bytes} 字节，{total} 帧通过校验，其中 {valid} 帧测距有效，"
          f"校验失败 {parser.checksum_errors} 次。")
    if not received_bytes:
        print("请检查供电、共地，以及模块 TXD 到转接线 RXD 的连接。", file=sys.stderr)
    elif not total:
        print("请核对波特率及模块是否输出 UART 标准 9 字节帧。", file=sys.stderr)
    return 0 if valid else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--list-ports", action="store_true", help="列出系统识别的串口")
    source.add_argument("--port", help="串口名，例如 COM5 或 /dev/ttyUSB0")
    cli.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="串口波特率")
    cli.add_argument("--read-timeout-s", type=float, default=DEFAULT_READ_TIMEOUT_S, help="串口读取超时，秒")
    cli.add_argument("--min-distance-cm", type=int, default=DEFAULT_LIMITS.min_distance_cm, help="有效距离下限，厘米")
    cli.add_argument("--max-distance-cm", type=int, default=DEFAULT_LIMITS.max_distance_cm, help="有效距离上限，厘米")
    cli.add_argument("--min-strength", type=int, default=DEFAULT_LIMITS.min_strength, help="有效信号强度下限")
    cli.add_argument("--seconds", type=float, help="采集秒数，省略时持续到 Ctrl+C")
    cli.add_argument("--csv", type=Path, help="保存校验通过的帧到一个新 CSV 文件")
    args = cli.parse_args()
    if args.baud <= 0:
        cli.error("--baud 必须大于 0")
    if not math.isfinite(args.read_timeout_s) or args.read_timeout_s <= 0:
        cli.error("--read-timeout-s 必须是大于 0 的有限数值")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        cli.error("--seconds 必须是大于 0 的有限数值")
    try:
        limits = TFminiPlusLimits(args.min_distance_cm, args.max_distance_cm, args.min_strength)
    except ValueError as exc:
        cli.error(str(exc))

    try:
        from serial import EIGHTBITS, PARITY_NONE, STOPBITS_ONE, Serial, SerialException
        from serial.tools.list_ports import comports
    except ImportError:
        cli.exit(2, "需要 pyserial，请运行 python -m pip install pyserial\n")

    if args.list_ports:
        ports = sorted(comports())
        for port in ports:
            print(f"{port.device}\t{port.description}")
        if not ports:
            print("未发现串口。插入 USB 转串口后再试。")
        return 0

    try:
        with ExitStack() as stack:
            port = stack.enter_context(Serial(
                args.port, args.baud, bytesize=EIGHTBITS, parity=PARITY_NONE,
                stopbits=STOPBITS_ONE, timeout=args.read_timeout_s,
            ))
            csv_file = None
            if args.csv:
                csv_file = stack.enter_context(args.csv.open("x", encoding="utf-8", newline=""))
            print(f"正在从 {args.port} 读取 TFmini Plus（{args.baud} 8N1，标准 cm 帧），Ctrl+C 停止。", flush=True)
            return read_measurements(port, args.seconds, csv_file, limits)
    except SerialException as exc:
        cli.exit(1, f"串口 {args.port} 采集异常：{exc}\n")
    except OSError as exc:
        cli.exit(1, f"采集失败：{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
