import sys
import torch

def main():
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        print(f"GPU count: {count}")
        for i in range(count):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("NO GPU detected. Troubleshooting suggestions:")
        print(" - Ensure NVIDIA GPU is present and drivers installed.")
        print(" - Use Python 3.10 or 3.11; very new versions may lack CUDA wheels.")
        print(" - Reinstall torch with matching CUDA index, e.g. cu124 or cu121.")
        print(" - Check that you did NOT install the CPU-only wheel (look for '+cpu' in version).")

if __name__ == "__main__":
    main()
