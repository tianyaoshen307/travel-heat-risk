# -*- coding: utf-8 -*-
"""
项目主入口脚本 (main.py)

运行此脚本将启动完整的出行热风险分析和可视化流程。
它会调用 `scripts/plot.py` 中的主函数。
"""
import sys
import os

# 将项目根目录添加到Python的模块搜索路径中
# 这是一个好习惯，可以确保项目内的模块能够被正确导入
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from scripts.plot import main
from scripts.config import RESULTS_DIR, DATA_DIR # 导入配置

if __name__ == '__main__':
    # 检查 DATA_DIR 是否有效 (现在由 config.py 自动处理)
    # The check is now inside config.py, so we can remove the old one.
    print(f"Using data directory: {DATA_DIR}")

    # 创建 results 文件夹（如果不存在）
    if not os.path.isdir(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"已创建 '{RESULTS_DIR}' 文件夹用于存放输出结果。")

    # 调用主分析流程
    try:
        main()
    except ImportError as e:
        print(f"导入模块时出错: {e}")
        print("请确保您已安装所有必要的依赖库 (geopandas, matplotlib, etc.)")
        print("并且正在从项目根目录运行此脚本。")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"文件未找到错误: {e}")
        print("请检查 `plot.py` 中 main() 函数的文件路径配置是否正确 (CITIES, SHP_PATH, etc.)")
        sys.exit(1)
    except Exception as e:
        print(f"程序运行期间发生未知错误: {e}")
        sys.exit(1)
