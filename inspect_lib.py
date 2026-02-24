import inspect
from streamlit_lightweight_charts import renderLightweightCharts
import streamlit_lightweight_charts

print("Package file:", streamlit_lightweight_charts.__file__)
print("Function signature:", inspect.signature(renderLightweightCharts))
print("Docstring:", renderLightweightCharts.__doc__)
