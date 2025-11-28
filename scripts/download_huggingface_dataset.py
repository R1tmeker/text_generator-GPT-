#!/usr/bin/env python3
"""Скачивание качественных датасетов с HuggingFace для обучения GPT (Transformer)"""

from datasets import load_dataset
import os

def download_russian_text():
    """Скачивает русскоязычный датасет"""
    print("📥 Скачиваю русскоязычный датасет с HuggingFace...")
    
    try:
        # Используем tatoeba для русских текстов
        dataset = load_dataset("Helsinki-NLP/tatoeba_mt", "rus-eng", split="train[:10000]", trust_remote_code=True)
        
        texts = []
        for item in dataset:
            if 'sourceString' in item:
                texts.append(item['sourceString'])
        
        output_path = "data/raw/russian_hf.txt"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(texts))
        
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✅ Скачано русских текстов: {size_mb:.2f} MB")
        return True
    except Exception as e:
        print(f"⚠️ Ошибка: {e}")
        # Альтернативный источник
        try:
            dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train[:5000]")
            texts = [item['text'] for item in dataset if item['text'].strip()]
            
            output_path = "data/raw/russian_hf.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n\n'.join(texts))
            
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ Скачано текстов: {size_mb:.2f} MB")
            return True
        except Exception as e2:
            print(f"⚠️ Ошибка альтернативного источника: {e2}")
            return False

def download_code_dataset():
    """Скачивает датасет с кодом"""
    print("\n📥 Скачиваю датасет с кодом...")
    
    try:
        # The Stack - большой датасет с кодом
        dataset = load_dataset("bigcode/the-stack-smol", data_dir="data/python", split="train[:1000]", streaming=True)
        
        codes = []
        for i, item in enumerate(dataset):
            if i >= 1000:
                break
            if 'content' in item and len(item['content']) > 100:
                codes.append(item['content'])
        
        output_path = "data/raw/code_hf.txt"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n\n# ===== NEW FILE =====\n\n'.join(codes))
        
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✅ Скачано кода: {size_mb:.2f} MB")
        return True
    except Exception as e:
        print(f"⚠️ Ошибка: {e}")
        # Альтернатива - CodeSearchNet
        try:
            dataset = load_dataset("code_search_net", "python", split="train[:2000]")
            codes = [item['func_code_string'] for item in dataset if 'func_code_string' in item]
            
            output_path = "data/raw/code_hf.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n\n# ===== NEW FILE =====\n\n'.join(codes))
            
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ Скачано кода: {size_mb:.2f} MB")
            return True
        except Exception as e2:
            print(f"⚠️ Ошибка альтернативного источника: {e2}")
            return False

if __name__ == "__main__":
    download_russian_text()
    download_code_dataset()
