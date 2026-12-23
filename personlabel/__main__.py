import sys

from .cli import main

# Windows 上 DataLoader 的子进程会重新导入主模块，训练入口必须放在这个判断里。
if __name__ == "__main__":
    sys.exit(main())
