"""巡检组只需要实现这个函数。可在模块加载时初始化一次模型。"""


def segment(left_bgr):
    """输入为一张校正左图，uint8、H×W×3、BGR，无叠字。

    返回当前图中的候选列表。一个实例一个掩膜，坐标还原到输入图。
    已指定目标时只返回该窗。没找到返回 []。模型故障请抛异常。

    return [{"mask": mask_hw, "boundary": "glass", "score": 0.93}]
    """
    raise NotImplementedError("请在 provider.py 中接入分割模型，或用 --mask 测试已有掩膜")
