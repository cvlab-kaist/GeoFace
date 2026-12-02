"""Public entry point: synchronized cropped images -> canonical UV supervision."""
if __name__ == '__main__':
    import runpy
    runpy.run_module('preprocessing.reconstruct',run_name='__main__')
