from typing import Dict, Type
from tasks.base_task import BaseTask
from tasks.navigation_task import NavigationTask
from tasks.navigation_task_new import NavigationTaskNew
from tasks.navigation_task_new_cp import NavigationTaskNewCP
from tasks.navigation_task_new_cp_cp import NavigationTaskNewCPCP
from tasks.navigation_task_test_weizi import NavigationTaskTestWeizi
from tasks.navigation_task_with_path_info import NavigationTaskWithPathInfo

_task_registry: Dict[str, Type[BaseTask]] = {}

def register_task(name: str, task_class: Type[BaseTask]):

    _task_registry[name] = task_class

def create_task(task_name: str, *args, **kwargs) -> BaseTask:

    if task_name not in _task_registry:
        raise ValueError(f": {task_name}")
    return _task_registry[task_name](*args, **kwargs)


register_task("navigation", NavigationTask)
register_task("navigation_new", NavigationTaskNew)
register_task("navigation_new_cp", NavigationTaskNewCP)   # 顺序式导航任务
register_task("navigation_new_cp_cp", NavigationTaskNewCPCP)   # 顺序式导航任务
register_task("navigation_test_weizi", NavigationTaskTestWeizi)
register_task("navigation_task_test_weizi", NavigationTaskTestWeizi)
register_task("navigation_with_path_info", NavigationTaskWithPathInfo)
