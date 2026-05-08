from typing import Dict, Type
from controllers.base_controller import BaseController
from controllers.navigation_controller import NavigationController
from controllers.navigation_controller_new import NavigationControllerNew
from controllers.navigation_controller_smooth_12_16 import NavigationControllerSmooth1216
from controllers.navigation_controller_test_speed import NavigationController as NavigationControllerTestSpeed
from controllers.navigation_controller_parquet import NavigationControllerParquet

_controller_registry: Dict[str, Type[BaseController]] = {}

def register_controller(name: str, controller_class: Type[BaseController]):
    _controller_registry[name] = controller_class

def create_controller(controller_name: str, *args, **kwargs) -> BaseController:
    if controller_name not in _controller_registry:
        raise ValueError(f": {controller_name}")
    return _controller_registry[controller_name](*args, **kwargs)

register_controller("navigation", NavigationController)
register_controller("navigation_new", NavigationControllerNew)
register_controller("navigation_smooth_12_16", NavigationControllerSmooth1216) # 平滑式导航控制器
register_controller("navigation_test_speed", NavigationControllerTestSpeed) # 测试速度控制器
register_controller("navigation_parquet", NavigationControllerParquet) # Parquet格式导航控制器（支持相机数据收集）
