import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

st.title("FIFA World Cup 2022")
st.header("Các cầu thủ ghi bàn")

df = pd.read_csv(Path(__file__).parent / "data.txt")

st.subheader("Bảng dữ liệu cầu thủ")
st.dataframe(df)

st.subheader("Dữ liệu định tính")
st.write(df["Nationality"].unique())

st.subheader("Dữ liệu định lượng")
st.write(df.describe())

st.subheader("Câu hỏi 1 - Định tính")
st.write("Các cầu thủ trong bộ dữ liệu mang những quốc tịch nào?")
st.write("Trả lời: Các cầu thủ đến từ các quốc gia sau:")
st.write(", ".join(df["Nationality"].dropna().unique()))

st.subheader("Câu hỏi 2 - Định lượng")
st.write("Số bàn thắng trung bình của các cầu thủ là bao nhiêu?")

average = df["Goals"].mean()
st.write(f"Trả lời: Số bàn thắng trung bình của mỗi cầu thủ là {average:.2f} bàn.".replace(".", ",", 1))

st.header("Phân tích tương quan (Correlation)")
cols = ["Goals", "Minutes played", "Min/goal"]
corr = df[cols].corr()
matrix = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(corr, annot=True, mask=matrix, vmin=-1, vmax=1, cmap="coolwarm", ax=ax)
st.pyplot(fig)
plt.close(fig)

st.header("Phân tích đơn biến (Univariate Analysis)")
fig, axis = plt.subplots(2, 2, figsize=(10, 7))
for col, ax in zip(cols, axis.flat):
    sns.histplot(data=df, x=col, kde=True, color="blue", ax=ax)
    ax.set_title(col)
axis[1, 1].axis("off")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Nhận xét")
share = df["Goals"].between(1, 2).mean() * 100
st.write(f"- {share:.0f}% cầu thủ ghi từ 1 đến 2 bàn thắng.")
st.write(f"- Thời gian thi đấu dao động từ {df['Minutes played'].min()} đến {df['Minutes played'].max()} phút.")
st.write(f"- Có {(df['Goals'] > 4).sum()} cầu thủ ghi nhiều hơn 4 bàn thắng.")

st.header("Tương quan với số bàn thắng (Correlation with Goals)")
correlations = corr["Goals"].drop("Goals")
fig, ax = plt.subplots(figsize=(8, 4))
correlations.plot(kind="barh", color="skyblue", ax=ax)
ax.set_title("Correlation With Goals")
ax.set_xlabel("Correlation Coefficient")
ax.set_xlim(-1, 1)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Nhận xét")
st.write(f"- Hệ số tương quan giữa thời gian thi đấu và số bàn thắng: {correlations['Minutes played']:.2f}.")
st.write(f"- Hệ số tương quan giữa số phút/bàn và số bàn thắng: {correlations['Min/goal']:.2f}.")
st.caption("Tương quan không chứng minh quan hệ nhân quả. Min/goal được tính từ thời gian thi đấu và số bàn thắng.")
