import json

cells = {
    3: """# add your code here - consider creating a new cell for each section of code
# Remove users with fewer than 200 ratings and books with fewer
# than 100 ratings, as instructed.
user_counts = df_ratings['user'].value_counts()
df_ratings = df_ratings[df_ratings['user'].isin(
    user_counts[user_counts >= 200].index)]

book_counts = df_ratings['isbn'].value_counts()
df_ratings = df_ratings[df_ratings['isbn'].isin(
    book_counts[book_counts >= 100].index)]

# Join titles, then build a book-by-user rating matrix.
df = df_ratings.merge(df_books, on='isbn')
matrix = df.pivot_table(index='title', columns='user',
                        values='rating').fillna(0)

model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(csr_matrix(matrix.values))
print('matrix shape:', matrix.shape)
""",
    4: """# function to return recommended books - this will be tested
def get_recommends(book=""):
    distances, indices = model.kneighbors(
        matrix.loc[book].values.reshape(1, -1), n_neighbors=6)
    recommended = [
        [matrix.index[indices.flatten()[i]],
         float(distances.flatten()[i])]
        for i in range(1, 6)
    ]
    # Farthest of the five neighbours first, as in the example.
    recommended.sort(key=lambda item: item[1], reverse=True)
    return [book, recommended]
""",
}

with open('fcc_book_recommendation_knn.ipynb') as f:
    nb = json.load(f)

src1 = ''.join(nb['cells'][1]['source'])
zip_code = chr(10).join([
    'import zipfile',
    "with zipfile.ZipFile('book-crossings.zip') as z:",
    "    z.extractall('.')",
])
src1 = src1.replace('!unzip book-crossings.zip', zip_code)
nb['cells'][1]['source'] = src1.splitlines(keepends=True)

for index, source in cells.items():
    nb['cells'][index]['source'] = source.splitlines(keepends=True)
    nb['cells'][index]['outputs'] = []
    nb['cells'][index]['execution_count'] = None

with open('fcc_book_recommendation_knn.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('notebook updated')
