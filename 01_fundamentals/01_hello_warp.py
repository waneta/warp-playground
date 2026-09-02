"""
01 – Hello Warp
===============
最简单的 Warp 程序：一个对数组每个元素求平方的内核（kernel）。
当 CUDA 可用时在 GPU 上运行，否则回退到 CPU。

涵盖的概念：
  - 导入 Warp 并初始化
  - 声明 @wp.kernel 内核函数
  - 在设备上分配 wp.array 数组
  - 使用 wp.launch 启动内核
  - 将结果拷贝回 NumPy 进行检查
"""

import numpy as np
import warp as wp

# Warp 使用前必须初始化一次。在较新版本中调用 wp.init() 是可选的——
# 第一次启动内核时会自动初始化——但显式调用可以让启动信息在这里输出，
# 而不是等到后面才出现。
wp.init()


@wp.kernel
def square(input: wp.array(dtype=float), output: wp.array(dtype=float)):
    """对每个线程索引 i，执行 output[i] = input[i]^2。"""
    i = wp.tid()           # 线程索引 —— 每个数组元素对应一个线程
    output[i] = input[i] * input[i]


def main():
    # 优先使用 GPU（CUDA），不可用时回退到 CPU
    device = "cuda" if wp.is_cuda_available() else "cpu"
    print(f"Running on device: {device}\n")

    n = 8
    # 在 CPU（host）上生成输入数据：[0., 1., 2., ..., 7.]
    host_data = np.arange(n, dtype=np.float32)

    # 将 host 数据拷贝到目标设备（GPU 或 CPU）
    input_array = wp.array(host_data, dtype=float, device=device)
    # 在目标设备上分配输出数组，初始值为 0
    output_array = wp.zeros(n, dtype=float, device=device)

    # 启动内核
    wp.launch(
        kernel=square,
        dim=n,                              # 总共启动 n 个线程，每个线程处理一个元素
        inputs=[input_array, output_array], # 内核的参数列表（按声明顺序传入）
        device=device,
    )

    # .numpy() 将设备数组拷贝回 CPU，方便我们打印查看
    result = output_array.numpy()

    print("Input: ", host_data)
    print("Output (x²):", result)

    # 用 NumPy 计算期望值，验证结果是否正确
    expected = host_data ** 2
    assert np.allclose(result, expected), "Result mismatch!"
    print("\n✓ Results match expected values.")


if __name__ == "__main__":
    main()