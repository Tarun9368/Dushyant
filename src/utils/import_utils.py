def dynamic_import(target):
    """
    Dynamically imports a module and returns the function specified by the target string.
    
    Args:
        target (str): The target string in the format 'module:function'.
    
    Returns:
        function: The imported function.
    """
    import importlib

    def import_function(target):
        module_name, func_name = target.rsplit(":", 1)
        print(module_name, func_name)
        module = importlib.import_module(module_name)
        return getattr(module, func_name)

    return import_function(target=target)