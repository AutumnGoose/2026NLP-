# test_cuda_detailed.py
import torch

print("=== CUDA 详细诊断 ===")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用 (torch.cuda.is_available()): {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本 (torch.version.cuda): {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    
    try:
        # 尝试获取第一个 GPU 的名称
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    except Exception as e:
        print(f"获取 GPU 信息失败: {e}")
    
    print("\n尝试初始化 CUDA...")
    try:
        # 尝试创建一个小的 CUDA 张量
        x = torch.tensor([1.0, 2.0, 3.0]).cuda()
        print(f"✓ CUDA 初始化成功，创建了张量: {x}")
        print(f"张量设备: {x.device}")
    except RuntimeError as e:
        print(f"✗ CUDA 初始化失败: {e}")
        
    print("\n尝试直接调用 _lazy_init...")
    try:
        torch._C._cuda_init()
        print("✓ 直接初始化成功")
    except RuntimeError as e:
        print(f"✗ 直接初始化失败: {e}")
else:
    print("CUDA 不可用")

print("\n=== 系统信息 ===")
import platform
print(f"系统: {platform.system()} {platform.release()}")
print(f"Python: {platform.python_version()}")