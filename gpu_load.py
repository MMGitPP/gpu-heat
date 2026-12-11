#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gpu_load.py —— 显卡 80% 负载后台加热/压测（纯标准库，不需要安装任何第三方包）

原理：
  - 用 ctypes 调用系统自带 OpenCL.dll，让 RTX 显卡跑计算内核（无窗口、不占屏）
  - 按"占空比"闭环控制：跑一段内核 → 休息一段 → 实测比例逼近目标占比
  - 用 NVML 直接读温度/风扇/功耗，实时打印并写日志

用法：
  python gpu_load.py                 # 默认 80% 负载，后台稳定运行
  python gpu_load.py --duty 0.6      # 改成 60%
  python gpu_load.py --cpu 6         # 额外给 6 个 CPU 线程加压
  python gpu_load.py --seconds 600   # 跑 10 分钟后自动结束
  Ctrl+C 结束
"""

import argparse
import ctypes
import os
import sys
import time
import math

CL_SUCCESS = 0

# ---------------- OpenCL ----------------


class CLUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def load_opencl():
    path = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                        "System32", "OpenCL.dll")
    return ctypes.WinDLL(path)


def setup_opencl(cl):
    cl.clGetPlatformIDs.argtypes = [ctypes.c_uint,
                                    ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.POINTER(ctypes.c_uint)]
    cl.clGetPlatformIDs.restype = ctypes.c_int

    cl.clGetPlatformInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                     ctypes.c_size_t, ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_size_t)]
    cl.clGetPlatformInfo.restype = ctypes.c_int

    cl.clGetDeviceIDs.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint,
                                  ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.POINTER(ctypes.c_uint)]
    cl.clGetDeviceIDs.restype = ctypes.c_int

    cl.clGetDeviceInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t,
                                   ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    cl.clGetDeviceInfo.restype = ctypes.c_int

    cl.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    cl.clCreateContext.restype = ctypes.c_void_p

    cl.clCreateCommandQueue.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_int)]
    cl.clCreateCommandQueue.restype = ctypes.c_void_p

    cl.clCreateBuffer.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t,
                                  ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    cl.clCreateBuffer.restype = ctypes.c_void_p

    cl.clCreateProgramWithSource.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                             ctypes.POINTER(ctypes.c_char_p),
                                             ctypes.POINTER(ctypes.c_size_t),
                                             ctypes.POINTER(ctypes.c_int)]
    cl.clCreateProgramWithSource.restype = ctypes.c_void_p

    cl.clBuildProgram.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                  ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                  ctypes.c_void_p, ctypes.c_void_p]
    cl.clBuildProgram.restype = ctypes.c_int

    cl.clGetProgramBuildInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                         ctypes.c_size_t, ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_size_t)]
    cl.clGetProgramBuildInfo.restype = ctypes.c_int

    cl.clCreateKernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                  ctypes.POINTER(ctypes.c_int)]
    cl.clCreateKernel.restype = ctypes.c_void_p

    cl.clSetKernelArg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t,
                                  ctypes.c_void_p]
    cl.clSetKernelArg.restype = ctypes.c_int

    cl.clEnqueueNDRangeKernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                          ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.c_uint, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p)]
    cl.clEnqueueNDRangeKernel.restype = ctypes.c_int

    cl.clFinish.argtypes = [ctypes.c_void_p]
    cl.clFinish.restype = ctypes.c_int


KERNEL_SRC = r"""
__kernel void burn(__global float *out, const unsigned int iters, const float seed) {
    unsigned int gid  = get_global_id(0);
    float x = seed + (float)(gid & 1023u) * 0.001f;
    float y = 1.0f + (float)((gid >> 10) & 1023u) * 0.01f;
    float acc = 0.0f;
    for (unsigned int i = 0; i < iters; ++i) {
        x = x * 1.0009765625f + y * 0.5f;
        y = y * 0.9990234375f - x * 0.25f;
        acc += x * x + y;
        if (acc > 1.0e18f) { acc *= 1.0e-18f; }
        if (acc < -1.0e18f) { acc *= 1.0e-18f; }
    }
    out[gid] = acc;
}
"""


class GpuBurner:
    def __init__(self, global_size=1 << 20, iters=192):
        self.cl = load_opencl()
        setup_opencl(self.cl)

        n_plat = ctypes.c_uint(0)
        self._chk(self.cl.clGetPlatformIDs(0, None, ctypes.byref(n_plat)))
        plats = (ctypes.c_void_p * max(1, n_plat.value))()
        self._chk(self.cl.clGetPlatformIDs(n_plat.value, plats, None))

        platform = None
        device = None
        for p in plats:
            if not p:
                continue
            name = self._platform_name(p)
            n_dev = ctypes.c_uint(0)
            err = self.cl.clGetDeviceIDs(p, 4, 0, None, ctypes.byref(n_dev))  # 4 = GPU
            if err != 0 or n_dev.value == 0:
                continue
            devs = (ctypes.c_void_p * n_dev.value)()
            self.cl.clGetDeviceIDs(p, 4, n_dev.value, devs, None)
            if "NVIDIA" in name.upper() or platform is None:
                platform, device = p, devs[0]
                if "NVIDIA" in name.upper():
                    break
        if not platform:
            raise RuntimeError("没有找到 OpenCL GPU 设备")

        # CL_CONTEXT_PLATFORM 属性对（按 intptr 位宽构造）
        plat_val = ctypes.cast(platform, ctypes.c_void_p).value
        props_arr = (ctypes.c_ssize_t * 3)(0x1084, plat_val, 0)

        err = ctypes.c_int(0)
        self.ctx = self.cl.clCreateContext(ctypes.cast(props_arr, ctypes.c_void_p), 1,
                                           (ctypes.c_void_p * 1)(device),
                                           None, None, ctypes.byref(err))
        self._chk(err.value)

        self.queue = self.cl.clCreateCommandQueue(self.ctx, device, 0, ctypes.byref(err))
        self._chk(err.value)

        src = ctypes.c_char_p(KERNEL_SRC.encode("utf-8"))
        ln = ctypes.c_size_t(len(KERNEL_SRC))
        self.program = self.cl.clCreateProgramWithSource(
            self.ctx, 1, ctypes.byref(src), ctypes.byref(ln), ctypes.byref(err))
        self._chk(err.value)

        build_err = self.cl.clBuildProgram(self.program, 1,
                                           (ctypes.c_void_p * 1)(device),
                                           b"-cl-fast-relaxed-math", None, None)
        if build_err != 0:
            log = self._build_log(device)
            raise RuntimeError("内核编译失败: %s" % log)

        self.kernel = self.cl.clCreateKernel(self.program, b"burn", ctypes.byref(err))
        self._chk(err.value)

        self.global_size = global_size
        self.n = global_size
        self.buf = self.cl.clCreateBuffer(self.ctx, 1, ctypes.sizeof(ctypes.c_float) * self.n,
                                          None, ctypes.byref(err))
        self._chk(err.value)

        self.iters = ctypes.c_uint(iters)
        self.seed = ctypes.c_float(0.3141)
        self._set_args()

        self.device_name = self._device_name(device)
        self.platform_name = self._platform_name(platform)

    # ---- helpers ----
    def _chk(self, err):
        if err != CL_SUCCESS:
            raise RuntimeError("OpenCL 错误码 %d" % err)

    def _platform_name(self, p):
        buf = ctypes.create_string_buffer(256)
        self.cl.clGetPlatformInfo(p, 0x0902, 255, buf, None)  # CL_PLATFORM_NAME
        return buf.value.decode("utf-8", "ignore")

    def _device_name(self, d):
        buf = ctypes.create_string_buffer(256)
        self.cl.clGetDeviceInfo(d, 0x102B, 255, buf, None)  # CL_DEVICE_NAME
        return buf.value.decode("utf-8", "ignore")

    def _build_log(self, d):
        size = ctypes.c_size_t(0)
        self.cl.clGetProgramBuildInfo(self.program, d, 0x1183, 0, None,
                                      ctypes.byref(size))  # CL_PROGRAM_BUILD_LOG
        buf = ctypes.create_string_buffer(max(1, size.value))
        self.cl.clGetProgramBuildInfo(self.program, d, 0x1183, size.value, buf,
                                      ctypes.byref(size))
        return buf.value.decode("utf-8", "ignore")

    def _set_args(self):
        buf_arg = ctypes.c_void_p(self.buf)
        self.cl.clSetKernelArg(self.kernel, 0, ctypes.sizeof(buf_arg),
                               ctypes.byref(buf_arg))
        self.cl.clSetKernelArg(self.kernel, 1, ctypes.sizeof(self.iters),
                               ctypes.byref(self.iters))
        self.cl.clSetKernelArg(self.kernel, 2, ctypes.sizeof(self.seed),
                               ctypes.byref(self.seed))

    def run_once(self):
        gs = (ctypes.c_size_t * 1)(self.global_size)
        t0 = time.perf_counter()
        self._chk(self.cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1,
                                                 None, gs, None, 0, None, None))
        self._chk(self.cl.clFinish(self.queue))
        return time.perf_counter() - t0


# ---------------- NVML 监控 ----------------


class Nvml:
    def __init__(self):
        dll = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                           "System32", "nvml.dll")
        self.fn = ctypes.WinDLL(dll)
        self.fn.nvmlInit_v2.argtypes = []
        self.fn.nvmlInit_v2.restype = ctypes.c_int
        if self.fn.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit 失败")

        self.fn.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint,
                                                          ctypes.POINTER(ctypes.c_void_p)]
        h = ctypes.c_void_p()
        self.fn.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
        self.handle = h

        self.fn.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                                     ctypes.POINTER(ctypes.c_uint)]
        self.fn.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p,
                                                    ctypes.POINTER(ctypes.c_uint)]
        self.fn.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p,
                                                          ctypes.POINTER(CLUtil)]
        self.fn.nvmlDeviceGetFanSpeed.argtypes = [ctypes.c_void_p,
                                                  ctypes.POINTER(ctypes.c_uint)]

    def read(self):
        t = ctypes.c_uint(0)
        self.fn.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(t))  # 0 = GPU
        p = ctypes.c_uint(0)
        self.fn.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(p))
        u = CLUtil()
        self.fn.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(u))
        f = ctypes.c_uint(0)
        self.fn.nvmlDeviceGetFanSpeed(self.handle, ctypes.byref(f))
        return t.value, p.value / 1000.0, u.gpu, f.value


# ---------------- CPU 辅助负载 ----------------


def cpu_workers(n, duty, stop_flag):
    import threading

    def loop():
        cycle = 0.01
        while not stop_flag[0]:
            t_end = time.perf_counter() + cycle * duty
            while time.perf_counter() < t_end:
                pass
            time.sleep(cycle * (1 - duty))

    threads = [threading.Thread(target=loop, daemon=True) for _ in range(n)]
    for th in threads:
        th.start()
    return threads


# ---------------- 主逻辑 ----------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duty", type=float, default=0.80, help="目标负载占比 0.1-1.0")
    ap.add_argument("--iters", type=int, default=20000, help="内核迭代次数")
    ap.add_argument("--threads", type=int, default=1 << 20, help="GPU 线程数")
    ap.add_argument("--cpu", type=int, default=0, help="额外 CPU 线程数")
    ap.add_argument("--seconds", type=float, default=0, help="运行秒数，0=一直跑")
    ap.add_argument("--log", default=None, help="可选：日志文件路径（不填则不写文件）")
    args = ap.parse_args()

    duty = max(0.1, min(1.0, args.duty))
    log_path = args.log if args.log else None

    def log(msg):
        stamp = time.strftime("%H:%M:%S")
        line = "[%s] %s" % (stamp, msg)
        print(line, flush=True)
        if not log_path:
            return
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    burner = GpuBurner(global_size=args.threads, iters=args.iters)
    log("OpenCL 平台: %s / 设备: %s" % (burner.platform_name, burner.device_name))

    try:
        nv = Nvml()
    except Exception as e:
        nv = None
        log("NVML 不可用(%s)，后续不显示温度" % e)

    stop = [False]
    if args.cpu > 0:
        cpu_workers(args.cpu, duty, stop)
        log("附载 CPU 线程: %d" % args.cpu)

    # 预热，测单次内核耗时
    t = burner.run_once()
    log("单次内核耗时 %.1f ms，目标占比 %.0f%%" % (t * 1000, duty * 100))

    t_start = time.time()
    busy = 0.0
    tick = time.time()
    peak_temp = 0
    peak_power = 0.0
    peak_fan = 0
    overhead = 0.0015          # 单周期固定开销估计（启动、调度、Python 循环）
    last_busy, last_sleep = 0.0, 0.0
    prev_cycle_start = time.perf_counter()

    log("开始运行（Ctrl+C 结束）  时间  GPU%  温度  风扇%  功耗W  实际占比")
    try:
        while True:
            now = time.time()
            if args.seconds and (now - t_start) >= args.seconds:
                log("到达设定时长，结束。")
                break

            cycle_start = time.perf_counter()
            if cycle_start > prev_cycle_start:
                # 用上一周期实测结果更新固定开销估计
                sample = max(0.0, (cycle_start - prev_cycle_start) - last_busy - last_sleep)
                overhead = 0.8 * overhead + 0.2 * sample
            prev_cycle_start = cycle_start

            spent = burner.run_once()
            busy += spent

            # 目标周期 = 内核耗时 / 目标占比；扣掉内核本身和固定开销，剩下的就是该休息的时间
            target_cycle = spent / duty
            sleep_s = max(0.0, min(0.25, target_cycle - spent - overhead))
            if sleep_s > 0:
                time.sleep(sleep_s)
            last_busy, last_sleep = spent, sleep_s

            elapsed = time.time() - t_start
            ratio = busy / elapsed if elapsed > 0 else duty

            if time.time() - tick >= 3.0:
                tick = time.time()
                if nv:
                    temp, power, util, fan = nv.read()
                    peak_temp = max(peak_temp, temp)
                    peak_power = max(peak_power, power)
                    peak_fan = max(peak_fan, fan)
                    log("GPU %3d%%  %2d℃  风扇 %3d%%  %5.1fW  实际占比 %2.0f%%  开销 %.1fms"
                        % (util, temp, fan, power, ratio * 100, overhead * 1000))
                else:
                    log("实际占比 %2.0f%%" % (ratio * 100))
    except KeyboardInterrupt:
        log("收到 Ctrl+C，停止。")
    finally:
        stop[0] = True
        log("峰值：温度 %d℃ / 风扇 %d%% / 功耗 %.1fW"
            % (peak_temp, peak_fan, peak_power))


if __name__ == "__main__":
    main()
