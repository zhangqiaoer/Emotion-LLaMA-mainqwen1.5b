import os
import torch
import glob
import random

def inspect_pt_files(directory_path, sample_count=5):
    """
    探查指定目录下的 .pt 特征文件信息
    :param directory_path: 特征文件所在的文件夹路径
    :param sample_count: 随机抽取多少个文件进行详细展示
    """
    
    # 1. 获取所有 .pt 文件列表
    if not os.path.exists(directory_path):
        print(f"❌ 错误：目录不存在 -> {directory_path}")
        return

    pt_files = glob.glob(os.path.join(directory_path, "*.pt"))
    
    if not pt_files:
        print(f"❌ 错误：在目录中未找到任何 .pt 文件")
        return

    print(f"📂 发现文件总数: {len(pt_files)}")
    print(f"📄 示例文件名: {os.path.basename(pt_files[0])}")
    print("-" * 60)

    # 2. 随机抽取样本进行详细检查
    sample_files = random.sample(pt_files, min(sample_count, len(pt_files)))
    
    global_info = {
        "dtypes": {},
        "shapes": [],
        "is_dict": False,
        "keys_found": set()
    }

    for i, file_path in enumerate(sample_files):
        filename = os.path.basename(file_path)
        print(f"\n🔍 [样本 {i+1}] 正在分析: {filename} ...")
        
        try:
            # 加载文件 (map_location='cpu' 防止需要 GPU 环境)
            data = torch.load(file_path, map_location='cpu')
            
            print(f"   ✅ 加载成功")
            print(f"   📦 数据类型 (Python): {type(data)}")
            
            # 情况 A: 如果是 Tensor (直接是特征向量)
            if isinstance(data, torch.Tensor):
                print(f"   📏 形状 (Shape): {data.shape}")
                print(f"   🔢 数据类型 (Dtype): {data.dtype}")
                print(f"   📊 元素总数: {data.numel()}")
                print(f"   📉 数值范围: [{data.min():.4f}, {data.max():.4f}] (Mean: {data.mean():.4f})")
                
                # 记录统计信息
                shape_str = str(tuple(data.shape))
                global_info["shapes"].append(shape_str)
                dtype_str = str(data.dtype)
                global_info["dtypes"][dtype_str] = global_info["dtypes"].get(dtype_str, 0) + 1

            # 情况 B: 如果是字典 (常见于包含多模态或元数据的情况)
            elif isinstance(data, dict):
                global_info["is_dict"] = True
                print(f"   🔑 包含键值 (Keys): {list(data.keys())}")
                global_info["keys_found"].update(data.keys())
                
                for key, value in data.items():
                    if isinstance(value, torch.Tensor):
                        print(f"      - Key '{key}': Shape={value.shape}, Dtype={value.dtype}")
                        shape_str = f"{key}:{tuple(value.shape)}"
                        global_info["shapes"].append(shape_str)
                    else:
                        print(f"      - Key '{key}': Type={type(value)}, Value={value}")
            
            # 情况 C: 其他 (列表、元组等)
            else:
                print(f"   ⚠️ 未知结构: {type(data)}")
                if isinstance(data, (list, tuple)):
                    print(f"      长度: {len(data)}")
                    if len(data) > 0:
                        print(f"      第一个元素类型: {type(data[0])}")

        except Exception as e:
            print(f"   ❌ 加载失败: {str(e)}")

    # 3. 总结报告
    print("\n" + "=" * 60)
    print("📝 【探查总结报告】")
    print("=" * 60)
    
    if global_info["is_dict"]:
        print(f"🔑 发现字典结构，包含键: {global_info['keys_found']}")
        print("   👉 提示：如果是字典，通常其中一个 key (如 'feat', 'hidden', 'logits') 是你需要的特征向量。")
    else:
        print("✅ 数据结构为纯 Tensor (直接可用)")

    if global_info["shapes"]:
        # 去重并展示最常见的形状
        unique_shapes = list(set(global_info["shapes"]))
        print(f"📏 发现的特征维度形状 (Shape):")
        for s in unique_shapes[:5]: # 最多显示5种
            count = global_info["shapes"].count(s)
            print(f"   - {s} (出现 {count} 次)")
        
        # 尝试推断特征维度
        # 假设形状是 (Time, Dim) 或者 (Dim,) 或者 (Batch, Time, Dim)
        # 这里只是简单打印，具体含义需结合 MELD 语境
        first_shape_sample = unique_shapes[0]
        if "dict" not in first_shape_sample:
            # 简单的解析逻辑，仅针对纯 Tensor 情况
            try:
                # 清理字符串以便解析，例如 "(30, 768)"
                clean_s = first_shape_sample.replace("(", "").replace(")", "")
                dims = [int(x) for x in clean_s.split(",")]
                if len(dims) == 2:
                    print(f"   💡 推测: 这是一个序列特征。时间步长(T)={dims[0]}, 特征维度(D)={dims[1]}")
                    print(f"      (如果是音频，D={dims[1]} 可能是 Wav2Vec2(768), HuBERT(768/1024), 或 OpenSMILE(26/88等))")
                elif len(dims) == 1:
                    print(f"   💡 推测: 这是一个全局池化后的特征向量。特征维度(D)={dims[0]}")
            except:
                pass

    if global_info["dtypes"]:
        print(f"🔢 主要数据类型: {global_info['dtypes']}")
    
    print("=" * 60)
    print("💡 下一步建议:")
    print("   1. 如果 Shape 包含 768 或 1024，很可能是 BERT/Wav2Vec2/HuBERT 特征。")
    print("   2. 如果 Shape 包含 26, 88, 384 等较小数字，可能是 OpenSMILE 或 eGeMAPS 传统声学特征。")
    print("   3. 如果是字典，请确认哪个 key 对应音频特征，并在你的 DataLoader 中提取该 key。")

if __name__ == "__main__":
    # 替换为你实际的路径
    target_dir = "/home/zy/mywork/cmumosi-process/feature/trainvideo"
    inspect_pt_files(target_dir)