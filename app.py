import io
from collections import Counter

import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="YOLO 街景目标检测", layout="wide")


@st.cache_resource
def load_model():
    # 首次运行会自动下载 yolov8n.pt 权重
    return YOLO("yolov8n.pt")


model = load_model()

st.title("YOLO 街景目标检测")

# 侧边栏：阈值 + 上传图片
with st.sidebar:
    st.header("设置")
    conf = st.slider("置信度阈值", 0.1, 0.9, 0.5, 0.05)
    uploaded = st.file_uploader("上传街景图片", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("请在左侧上传一张街景图片开始分析")
    st.stop()

# 读取上传图片为 RGB
image_pil = Image.open(uploaded).convert("RGB")
image_np = np.array(image_pil)

# 推理
results = model(image_np, conf=conf)
r = results[0]

# 解析检测明细
rows = []
for box in r.boxes:
    c = float(box.conf[0])
    if c < conf:
        continue
    cls = r.names[int(box.cls[0])]
    x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
    rows.append({
        "类别": cls,
        "置信度": round(c, 2),
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
    })

# 结果图（ultralytics 输出为 BGR，需转 RGB 再显示）
annotated = r.plot()
annotated_rgb = annotated[:, :, ::-1]

col1, col2 = st.columns(2)
with col1:
    st.subheader("原图")
    st.image(image_pil, use_container_width=True)
with col2:
    st.subheader("检测结果")
    st.image(annotated_rgb, use_container_width=True)

# 下载结果图
buf = io.BytesIO()
Image.fromarray(annotated_rgb).save(buf, format="JPEG")
st.download_button(
    "下载结果图",
    buf.getvalue(),
    file_name="result.jpg",
    mime="image/jpeg",
)

# 各类别数量统计
count = Counter(row["类别"] for row in rows)
st.subheader("各类别数量")
st.table({"类别": list(count.keys()), "数量": list(count.values())})

st.subheader("检测明细")
if rows:
    st.dataframe(rows, use_container_width=True)
else:
    st.write("未检测到达到阈值的目标")
