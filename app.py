import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title='Football Analytics', page_icon='⚽', layout='centered')

st.sidebar.title('Football Analytics')
page = st.sidebar.radio('Menu', ['Trang chủ', 'Dữ liệu cầu thủ', 'Câu hỏi và trả lời', 'Phân tích đơn biến', 'Phân tích tương quan'])

path = Path(__file__).parent / 'data.txt'
if not path.exists():
    st.error('Hãy đặt data.txt cùng thư mục với app.py.')
    st.stop()

df = pd.read_csv(path)
cols = ['Goals', 'Minutes played', 'Min/goal']

if page == 'Trang chủ':
    st.title('⚽ FIFA World Cup 2022')
    st.write('Ứng dụng phân tích dữ liệu các cầu thủ ghi bàn tại World Cup 2022.')
    a, b, c = st.columns(3)
    a.metric('Cầu thủ', len(df))
    b.metric('Quốc tịch', df['Nationality'].nunique())
    c.metric('Bàn thắng cao nhất', df['Goals'].max())
    st.header('Chức năng')
    st.markdown('1. Khám phá dữ liệu cầu thủ\n2. Trả lời câu hỏi định tính và định lượng\n3. Phân tích đơn biến\n4. Phân tích tương quan')
    st.caption('Nguồn dữ liệu: Statbunker – FIFA World Cup 2022')

elif page == 'Dữ liệu cầu thủ':
    st.title('Dữ liệu cầu thủ')
    st.dataframe(df)
    st.subheader('Dữ liệu định tính')
    st.write(', '.join(df['Nationality'].dropna().unique()))
    st.subheader('Dữ liệu định lượng')
    st.dataframe(df[cols].describe())

elif page == 'Câu hỏi và trả lời':
    st.title('Câu hỏi và trả lời')
    st.subheader('Câu hỏi 1 - Định tính')
    st.write('Các cầu thủ trong bộ dữ liệu mang những quốc tịch nào?')
    st.code('df["Nationality"].unique()', language='python')
    st.write('Trả lời: ' + ', '.join(df['Nationality'].dropna().unique()))
    st.subheader('Câu hỏi 2 - Định lượng')
    st.write('Số bàn thắng trung bình của các cầu thủ là bao nhiêu?')
    st.code('df["Goals"].mean()', language='python')
    average = f'{df["Goals"].mean():.2f}'.replace('.', ',')
    st.write(f'Trả lời: Số bàn thắng trung bình của mỗi cầu thủ là {average} bàn.')

elif page == 'Phân tích đơn biến':
    st.title('Phân tích đơn biến')
    fig, axis = plt.subplots(2, 2, figsize=(9, 6))
    for col, ax in zip(cols, axis.flat):
        sns.histplot(data=df, x=col, kde=True, ax=ax, discrete=(col == 'Goals'))
        ax.set_title(col)
    axis[1, 1].axis('off')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Nhận xét')
    st.write(f'- {df["Goals"].between(1, 2).mean()*100:.0f}% cầu thủ ghi từ 1 đến 2 bàn thắng.')
    st.write(f'- Thời gian thi đấu từ {df["Minutes played"].min()} đến {df["Minutes played"].max()} phút.')
    st.write(f'- Có {(df["Goals"] > 4).sum()} cầu thủ ghi nhiều hơn 4 bàn thắng.')

elif page == 'Phân tích tương quan':
    st.title('Phân tích tương quan')
    corr = df[cols].corr()
    matrix = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(corr, annot=True, mask=matrix, cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Tương quan với số bàn thắng')
    correlations = corr['Goals'].drop('Goals')
    fig, ax = plt.subplots(figsize=(6, 3))
    correlations.plot(kind='barh', ax=ax)
    ax.set_xlim(-1, 1)
    ax.set_xlabel('Correlation coefficient')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Nhận xét')
    st.write(f'- Tương quan giữa thời gian thi đấu và số bàn thắng: {correlations["Minutes played"]:.2f}.')
    st.write(f'- Tương quan giữa số phút/bàn và số bàn thắng: {correlations["Min/goal"]:.2f}.')
    st.caption('Tương quan không chứng minh quan hệ nhân quả. Min/goal được tính từ thời gian thi đấu và số bàn thắng.')
