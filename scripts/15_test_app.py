from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app/streamlit_app.py", default_timeout=180).run()
print("exceptions(初始):", [e.value for e in at.exception]); print("metrics:", [m.value for m in at.metric])
# 手動輸入: 填入價格 400
ni = [n for n in at.number_input if n.label.startswith("你的刊登價")][0]; ni.set_value(400).run()
print("exceptions:", [e.value for e in at.exception]); print("alerts:", [x.value for x in at.error] + [x.value for x in at.warning] + [x.value for x in at.success])
# ID 查詢: 取 test 房源
import pandas as pd; sp = pd.read_csv("split_ids.csv", encoding="utf-8-sig"); tid = int(sp[sp.split == "test"].id.iloc[0])
idn = [n for n in at.number_input if n.label == "房源 ID"][0]; idn.set_value(tid).run(); print("exceptions:", [e.value for e in at.exception]); print("metrics:", [m.value for m in at.metric], [c.value for c in at.caption][:3])
