import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title='Football Analytics', page_icon='⚽', layout='centered')

st.sidebar.title('Football Analytics')
page = st.sidebar.radio('Menu', ['Trang chủ', 'Dữ liệu cầu thủ', 'Câu hỏi và trả lời', 'Phân tích đơn biến', 'Phân tích tương quan', 'Dự đoán đơn biến', 'Dự đoán đa biến', 'Kết luận'])

path = Path(__file__).parent / 'data.txt'
if not path.exists():
    st.error('Hãy đặt data.txt cùng thư mục với app.py.')
    st.stop()

df = pd.read_csv(path)
cols = ['Goals', 'Minutes played', 'Min/goal']
raw = df.copy()
for col in cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
for col in ['Players', 'Nationality']:
    df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
df = df.dropna(subset=['Players', 'Nationality'] + cols).drop_duplicates()
df = df[(df['Goals'] > 0) & (df['Minutes played'] > 0)].reset_index(drop=True)
if len(df) < 10:
    st.error('Không đủ dữ liệu hợp lệ.')
    st.stop()

# Cùng tập huấn luyện và kiểm tra cho cả hai mô hình
X = df[['Minutes played']]
y = df['Goals']
train, test = train_test_split(df.index, test_size=0.2, random_state=42)
counts = df.loc[train, 'Nationality'].value_counts()
common = counts[counts >= 4].index

def encode(data):
    features = data[['Minutes played', 'Nationality']].copy()
    features['Nationality'] = features['Nationality'].where(features['Nationality'].isin(common), 'Other')
    return pd.get_dummies(features, columns=['Nationality'], dtype=int)

# Cố định cột mã hóa theo tập huấn luyện, kể cả khi dự đoán một dòng.
X_multi_train = encode(df.loc[train])
feature_columns = X_multi_train.columns.drop(sorted(c for c in X_multi_train.columns if c.startswith('Nationality_'))[0]) if any(c.startswith('Nationality_') for c in X_multi_train.columns) else X_multi_train.columns

def transform(data):
    return encode(data).reindex(columns=feature_columns, fill_value=0)

X_multi = transform(df)
model = LinearRegression().fit(X.loc[train], y.loc[train])
model_multi = LinearRegression().fit(X_multi.loc[train], y.loc[train])
pred = model.predict(X.loc[test])
pred_multi = model_multi.predict(X_multi.loc[test])
results = pd.DataFrame({'Mô hình': ['Đơn biến', 'Đa biến'], 'MAE': [mean_absolute_error(y.loc[test], pred), mean_absolute_error(y.loc[test], pred_multi)], 'R²': [r2_score(y.loc[test], pred), r2_score(y.loc[test], pred_multi)]})


if page == 'Trang chủ':
    st.title('⚽ FIFA World Cup 2022')
    st.write('Ứng dụng phân tích dữ liệu các cầu thủ ghi bàn tại World Cup 2022.')
    a, b, c = st.columns(3)
    a.metric('Cầu thủ', len(df))
    b.metric('Quốc tịch', df['Nationality'].nunique())
    c.metric('Bàn thắng cao nhất', df['Goals'].max())
    st.header('Phát biểu vấn đề')
    st.write('Tìm hiểu đặc điểm ghi bàn và mối liên hệ giữa thời gian thi đấu với số bàn thắng của cầu thủ.')
    st.header('Chức năng')
    st.markdown('1. Khám phá dữ liệu cầu thủ\n2. Trả lời câu hỏi định tính và định lượng\n3. Phân tích đơn biến\n4. Phân tích tương quan\n5. Dự đoán đơn biến và đa biến\n6. So sánh mô hình')
    # st.caption('Nguồn dữ liệu: Statbunker – FIFA World Cup 2022')

elif page == 'Dữ liệu cầu thủ':
    st.title('Dữ liệu cầu thủ')
    st.write(f'Dữ liệu ban đầu: {len(raw)} dòng; sau làm sạch: {len(df)} dòng.')
    st.write('Số giá trị thiếu ban đầu:')
    st.write(raw.isna().sum())
    st.write(f'Số dòng trùng lặp ban đầu: {raw.duplicated().sum()}')
    st.dataframe(df)
    st.subheader('Lọc và sắp xếp')
    country = st.selectbox('Quốc tịch', ['Tất cả'] + sorted(df['Nationality'].unique().tolist()))
    minimum = st.number_input('Số bàn thắng tối thiểu', min_value=0, value=0)
    filtered = df[df['Goals'] >= minimum]
    if country != 'Tất cả':
        filtered = filtered[filtered['Nationality'] == country]
    st.dataframe(filtered.sort_values('Goals', ascending=False))
    st.subheader('Nhóm theo quốc tịch')
    grouped = df.groupby('Nationality')['Goals'].agg(['count', 'sum', 'mean'])
    st.dataframe(grouped.sort_values('sum', ascending=False))
    st.bar_chart(grouped['count'])
    st.subheader('10 cầu thủ ghi nhiều bàn nhất')
    st.bar_chart(df.nlargest(10, 'Goals').set_index('Players')['Goals'])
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
    # st.caption('Tương quan không chứng minh quan hệ nhân quả. Min/goal được tính từ thời gian thi đấu và số bàn thắng.')

    st.subheader('Biểu đồ phân tán')
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='Minutes played', y='Goals', ax=ax)
    st.pyplot(fig)
    plt.close(fig)

elif page == 'Dự đoán đơn biến':
    st.title('Hồi quy tuyến tính đơn biến')
    st.write('Câu hỏi: Có thể dự đoán số bàn thắng từ thời gian thi đấu không?')
    st.write('X: Minutes played; y: Goals. Huấn luyện 80%, kiểm tra 20%.')
    line = np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 100)
    fig, ax = plt.subplots()
    ax.scatter(X.iloc[:, 0], y, label='Actual')
    ax.plot(line, model.intercept_ + model.coef_[0]*line, color='red', label='Regression')
    ax.set(xlabel='Minutes played', ylabel='Goals')
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.write(f'Phương trình: y = {model.intercept_:.3f} + {model.coef_[0]:.5f} × X')
    st.dataframe(results.iloc[[0]])
    minutes = st.number_input('Số phút thi đấu', min_value=int(X.min().iloc[0]), max_value=int(X.max().iloc[0]), value=int(X.median().iloc[0]))
    st.write(f'Số bàn thắng dự đoán: {model.predict(pd.DataFrame({"Minutes played": [minutes]}))[0]:.2f}')

elif page == 'Dự đoán đa biến':
    st.title('Hồi quy tuyến tính đa biến')
    st.write('Câu hỏi: Thời gian thi đấu và quốc tịch có thể dự đoán số bàn thắng không?')
    st.write('X: Minutes played và Nationality (One-Hot Encoding); y: Goals.')
    # st.caption('Không dùng Min/goal vì được tính từ Goals. Quốc tịch có dưới 4 cầu thủ trong tập huấn luyện được gộp thành Other.')
    st.write('Nhóm quốc tịch giữ riêng:', ', '.join(common))
    st.subheader('1. Phân chia dữ liệu 80% và 20%')
    a, b = st.columns(2)
    a.metric('Huấn luyện (80%)', len(train))
    b.metric('Kiểm tra (20%)', len(test))
    fields = ['Players', 'Nationality', 'Minutes played', 'Goals']
    st.write('Tập huấn luyện')
    st.dataframe(df.loc[train, fields].reset_index(drop=True))
    st.write('Tập kiểm tra')
    st.dataframe(df.loc[test, fields].reset_index(drop=True))
    st.subheader('2. Huấn luyện và kiểm tra')
    st.code('model_multi.fit(X_multi.loc[train], y.loc[train])\npred_multi = model_multi.predict(X_multi.loc[test])')
    st.write('Hệ số chặn:', model_multi.intercept_)
    st.dataframe(pd.DataFrame({'Biến': X_multi.columns, 'Hệ số': model_multi.coef_}))
    pred_train = model_multi.predict(X_multi.loc[train])
    metrics = []
    for label, indices, predictions in [('Huấn luyện (80%)', train, pred_train), ('Kiểm tra (20%)', test, pred_multi)]:
        actual = y.loc[indices]
        table = df.loc[indices, fields].copy()
        table['Predicted Goals'] = predictions
        table['Absolute Error'] = abs(actual - predictions)
        table['Squared Error'] = (actual - predictions)**2
        st.write(label)
        st.dataframe(table.round(4).reset_index(drop=True))
        sse = ((actual - predictions)**2).sum()
        sst = ((actual - actual.mean())**2).sum()
        metrics.append({'Tập dữ liệu': label, 'SSE': sse, 'SST': sst, 'MAE': mean_absolute_error(actual, predictions), 'R²': r2_score(actual, predictions)})
    st.subheader('3. Đánh giá mô hình')
    st.latex(r'R^2 = 1 - \frac{SSE}{SST}')
    st.dataframe(pd.DataFrame(metrics).round(4))
    for m in metrics:
        st.write(f"{m['Tập dữ liệu']}: R² = 1 - {m['SSE']:.4f} / {m['SST']:.4f} = {m['R²']:.4f}" if m['SST'] else 'SST bằng 0; công thức R² không xác định.')
    fig, ax = plt.subplots()
    ax.scatter(y.loc[train], pred_train, label='Training (80%)', alpha=0.6)
    ax.scatter(y.loc[test], pred_multi, label='Testing (20%)')
    lo = min(y.min(), pred_train.min(), pred_multi.min())
    hi = max(y.max(), pred_train.max(), pred_multi.max())
    ax.plot([lo, hi], [lo, hi], 'r--', label='Ideal prediction')
    ax.set(xlabel='Actual goals', ylabel='Predicted goals')
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('4. Dự đoán số bàn thắng')
    country = st.selectbox('Quốc tịch (có trong tập huấn luyện)', sorted(df.loc[train, 'Nationality'].unique().tolist()))
    minutes = st.number_input('Số phút thi đấu', min_value=int(X.min().iloc[0]), max_value=int(X.max().iloc[0]), value=int(X.median().iloc[0]))
    line = np.linspace(X.min().iloc[0], X.max().iloc[0], 100)
    inputs = transform(pd.DataFrame({'Minutes played': line, 'Nationality': [country]*len(line)}))
    fig, ax = plt.subplots()
    subset = df[df['Nationality'] == country]
    ax.scatter(subset['Minutes played'], subset['Goals'])
    ax.plot(line, model_multi.predict(inputs), color='red')
    ax.set(xlabel='Minutes played', ylabel='Goals', title=country)
    st.pyplot(fig)
    plt.close(fig)
    new = transform(pd.DataFrame({'Minutes played': [minutes], 'Nationality': [country]}))
    st.write(f'Số bàn thắng dự đoán: {model_multi.predict(new)[0]:.2f}')
    # st.caption('Đường hồi quy theo thời gian khi giữ cố định quốc tịch. Kết quả có thể là số lẻ hoặc âm do đặc điểm hồi quy tuyến tính.')

elif page == 'Kết luận':
    st.title('Kết luận')
    st.header('Mini Project 1')
    st.write(f'Bộ dữ liệu có {len(df)} cầu thủ từ {df["Nationality"].nunique()} quốc gia. Trung bình mỗi cầu thủ ghi {y.mean():.2f} bàn.')
    st.write(f'Cầu thủ ghi nhiều bàn nhất: {df.loc[y.idxmax(), "Players"]} ({y.max()} bàn).')
    st.write(f'Tương quan giữa thời gian thi đấu và số bàn thắng: {X.iloc[:, 0].corr(y):.2f}.')
    st.header('Mini Project 2')
    st.dataframe(results)
    st.write('Mô hình có MAE thấp nhất: ' + results.loc[results['MAE'].idxmin(), 'Mô hình'])
    st.write('Mô hình có R² cao nhất: ' + results.loc[results['R²'].idxmax(), 'Mô hình'])
    # st.caption('R² có thể âm. Cách gộp quốc tịch đã được thử trên bộ dữ liệu hiện tại; kết quả chỉ mang tính minh họa, chưa được xác nhận trên dữ liệu độc lập.')
