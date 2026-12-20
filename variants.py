import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

df_books = pd.read_csv('BX-Books.csv', encoding='ISO-8859-1', sep=';',
                       usecols=['ISBN', 'Book-Title'],
                       dtype={'ISBN': 'str', 'Book-Title': 'str'})
df_books.columns = ['isbn', 'title']
df_ratings = pd.read_csv('BX-Book-Ratings.csv', encoding='ISO-8859-1',
                         sep=';',
                         usecols=['User-ID', 'ISBN', 'Book-Rating'],
                         dtype={'User-ID': 'int32', 'ISBN': 'str',
                                'Book-Rating': 'float32'})
df_ratings.columns = ['user', 'isbn', 'rating']
print(df_books.shape, df_ratings.shape)


def run(name, df):
    d = df.merge(df_books, on='isbn')
    m = d.pivot_table(index='title', columns='user',
                      values='rating').fillna(0)
    model = NearestNeighbors(metric='cosine', algorithm='brute')
    model.fit(csr_matrix(m.values))
    book = "Where the Heart Is (Oprah's Book Club (Paperback))"
    if book not in m.index:
        print(name, m.shape, 'book missing')
        return
    dist, idx = model.kneighbors(
        m.loc[book].values.reshape(1, -1), n_neighbors=6)
    rec = [[m.index[idx.flatten()[i]], round(float(dist.flatten()[i]), 3)]
           for i in range(1, 6)]
    rec.sort(key=lambda x: x[1], reverse=True)
    print(name, m.shape, rec)


uc = df_ratings['user'].value_counts()
bc = df_ratings['isbn'].value_counts()
run('both-original', df_ratings[
    df_ratings['user'].isin(uc[uc >= 200].index)
    & df_ratings['isbn'].isin(bc[bc >= 100].index)])
d1 = df_ratings[df_ratings['isbn'].isin(bc[bc >= 100].index)]
uc2 = d1['user'].value_counts()
run('book-first-seq', d1[d1['user'].isin(uc2[uc2 >= 200].index)])
run('explicit-both-original', df_ratings[
    (df_ratings['rating'] > 0)
    & df_ratings['user'].isin(uc[uc >= 200].index)
    & df_ratings['isbn'].isin(bc[bc >= 100].index)])
# Title-level book counts, users counted on the original data
df_merged = df_ratings.merge(df_books, on='isbn')
tc = df_merged['title'].value_counts()
run('title-counts', df_merged[
    df_merged['user'].isin(uc[uc >= 200].index)
    & df_merged['title'].isin(tc[tc >= 100].index)])
