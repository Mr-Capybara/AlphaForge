from alphagen.data.expression import Feature, Ref
from alphagen_qlib.stock_data import FeatureType


high = Feature(FeatureType.HIGH)
low = Feature(FeatureType.LOW)
volume = Feature(FeatureType.VOLUME)
open_ = Feature(FeatureType.OPEN)
close = Feature(FeatureType.CLOSE)
vwap = Feature(FeatureType.VWAP)
# target = Ref(close, -20) / close - 1
target = Ref(vwap,-21)/Ref(vwap,-1)-1
import os
if os.environ.get('ALPHAX_PROTOCOL') == 'plan8-v1':
    from alphax_benchmark.data import target as benchmark_target
    target = benchmark_target(Ref(close, -20) / close - 1)
