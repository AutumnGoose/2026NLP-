import torch
import transformers
from transformers import AutoTokenizer
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import os
import time
import json

def convert_image(input_string, filename='tmp.png'):
    width, height = 200, 75
    img = Image.new('RGB', (width, height), color=(255,255,255))
    d = ImageDraw.Draw(img)
    
    # 尝试加载字体
    try:
        fnt = ImageFont.truetype("font/helvetica.ttf", 40)
    except:
        # 如果字体文件不存在，使用默认字体
        try:
            fnt = ImageFont.truetype("arial.ttf", 40)
        except:
            fnt = ImageFont.load_default()
    
    # 使用 textbbox 获取文本边界框（Pillow 9.0.0+ 兼容）
    bbox = d.textbbox((0, 0), input_string, font=fnt)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # 计算文本位置（居中）
    x = (width - text_width) / 2
    y = (height - text_height) / 2
    
    d.text((x, y), input_string, fill=(0, 0, 0), font=fnt)
    img.save(filename)

def get_vec_of_image(image_path,img2vec):
    img = Image.open(image_path)
    vec = img2vec.get_vec(img, tensor=True)
    return vec

def get_suffix_vocab_list(tokenizer, adding_pad=False,model_name='bert-base-uncased'):
    words_info = [(tok, ids) for tok, ids in tokenizer.vocab.items()]
    words_info=sorted(words_info)
    suffix_id_list = []
    if adding_pad:
        suffix_id_list.append(tokenizer.encode('[PAD]')[1])
    if model_name=='bert-base-uncased':
        for word, id in words_info:
            if word.startswith('##'):
                suffix_id_list.append(id)
    elif model_name=='roberta-base' or model_name=='gpt2-medium':
        for word, id in words_info:
            if not word.startswith('Ġ'):
                suffix_id_list.append(id)
    elif model_name=='xlnet-base-cased' or model_name=='albert-base-v1':
        for word, id in words_info:
            if not word.startswith('▁'):
                suffix_id_list.append(id)
    else:
        raise Exception('model name error')
    return suffix_id_list

def main():
    img2vec = Img2Vec(cuda=True, model='resnet50')
    
    # 修改这里：加载本地模型
    local_model_path = "./models/bert-base-uncased"  # 你的本地模型路径
    
    # 检查模型文件是否存在
    if os.path.exists(local_model_path):
        print(f"加载本地模型: {local_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    else:
        # 如果本地模型不存在，尝试在线下载
        print("本地模型不存在，尝试在线下载...")
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用镜像
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    suffix_ids = get_suffix_vocab_list(tokenizer, adding_pad=False, model_name='bert-base-uncased')
    suffixs = [tokenizer.convert_ids_to_tokens(id) for id in suffix_ids]
    
    # 创建输出目录
    os.makedirs("output", exist_ok=True)
    
    result = dict()
    for id, suffix in zip(suffix_ids, suffixs):
        # 生成图片文件名
        img_filename = f"output/suffix_{id}.png"
        convert_image(suffix, img_filename)
        vec = get_vec_of_image(img_filename, img2vec)
        result[id] = vec.squeeze()
        
        # 每处理10个显示一次进度
        if (suffix_ids.index(id) + 1) % 10 == 0:
            print(f"已处理 {suffix_ids.index(id) + 1}/{len(suffix_ids)} 个后缀")
    
    print(f"总共处理了 {len(result)} 个后缀")
    
    # 保存结果
    output_file = "output/suffix_visual_tensor_bert-base-uncased.pth"
    torch.save(result, output_file)
    print(f"结果已保存到: {output_file}")
    
    # 可选：保存为JSON格式便于查看
    json_result = {str(k): v.tolist() for k, v in result.items()}
    with open("output/suffix_visual_tensor.json", "w") as f:
        json.dump(json_result, f)
    print("JSON格式结果已保存")

if __name__ == '__main__':
    s = time.time()
    main()
    print(f"Total time {(time.time()-s)/60} minutes")