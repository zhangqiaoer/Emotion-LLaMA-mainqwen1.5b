"""仅为MELD注册新增组件，随后调用原MOSI训练入口和Runner。"""
from minigpt4.datasets.builders.meld_single_builder import MELDSingleBuilder
from minigpt4.tasks.meld_single_sft import MELDSingleSFTTask
from train import main

if __name__ == '__main__':
    main()
