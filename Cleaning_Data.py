import pandas as pd

# Показывать все колонки без скрытия в многоточие
pd.set_option("display.max_columns", None)

# Расширить допустимую ширину строки в консоли
pd.set_option("display.width", 1000)

# Показывать до 100 строк перед тем, как обрезать в многоточие
pd.set_option("display.max_rows", 100)

df = pd.read_csv('BankChurners.csv')

# Кол-во строк и колонок
#print(df.shape)
#print(df.columns)
#print(df.dtypes)

# Извлеччение колонки таргета
target_series = df['Attrition_Flag']

# Распределение таргета
#print(df['Attrition_Flag'].value_counts(normalize=True) * 100)

# Выводит последние 2 колонки 5 перых строк
#print(df.iloc[:5, -2:])

# Выделяем только текстовые колонки
#categorial_cols = df.select_dtypes(include=['string', 'object'])

#print("Выбранные колонки:", list(categorial_cols))

# for i in categorial_cols:
#     print(f'-- {i} --')
#     print(df[i].value_counts())\



# ОЧИСТКА ДАННЫХ

# Удаляем 3 колонки
df = df.drop(columns=['CLIENTNUM'])
df = df.drop(columns=df.columns[-2:])
#print(list(df.columns))

# Выводим распределение колонок Кредитный лимит, Сумма транзакций всего, Количество транзакций
#print(df[['Credit_Limit', 'Total_Trans_Amt', 'Total_Trans_Ct']].describe())

# Заменяем таргет на 0 и 1 в новую колонку
df['Target'] = df['Attrition_Flag'].map({'Existing Customer': 0, 'Attrited Customer': 1})

# Проверка на сохранение пропорции таргета
#print(df['Target'].value_counts(normalize=True) * 100)

# Зависимость этих колонок от таргета
#print(df.groupby("Target")[["Credit_Limit", "Total_Trans_Amt", "Total_Trans_Ct"]].agg(["mean", "median"]).T)

# Зависимость таргета от разных колонок с малым количеством(фиксированных) значений
#print(df.groupby('Contacts_Count_12_mon')["Target"].mean() * 100)
#print(df.groupby('Months_Inactive_12_mon')["Target"].mean() * 100)

# Зависимость суммы трат(Amt, Amount) от таргета и количества(Ct, Count) от таргета
#print(df.groupby("Target")[["Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"]].median())

# Колонка Средний чек за год
df['Avg_Trans_Amt'] = df['Total_Trans_Amt'] / df['Total_Trans_Ct']

# Колонка отношение динамики количества трат к динамике суммы
df['Ct_to_Amt_Chng_ratio'] = (df["Total_Ct_Chng_Q4_Q1"] / df["Total_Amt_Chng_Q4_Q1"] + 1e-6)

# Зависимость новых колонок от таргета
#print(df.groupby('Target')['Avg_Trans_Amt'].median().round(2))
#print(df.groupby('Target')['Ct_to_Amt_Chng_ratio'].median().round(2))

# Зависимость долга перенесенного на след месяц(Revolving) и исчерпания кредитного лимита(Utilization) от таргета
#print(df.groupby('Target')[['Total_Revolving_Bal', 'Avg_Utilization_Ratio']].agg(['mean', 'median']).round(3))

# Новый столбец: (1) если долг на след месяц 0, если нет то (0)
# Проще: Флаг обнуления долга
df['Is_Zero_Revolving'] = (df['Total_Revolving_Bal'] == 0).astype(int)

# (0): Сколько ушедших среди тех у кого есть долг на след месяц
# (1): сколько ушедших среди тех у кого нет долга на след месяц
#print(df.groupby('Is_Zero_Revolving')['Target'].mean() * 100)

# Новый столбец: Нулевой долг и Больше 3 контактов за год
df['Zero_Dept_And_High_Contacts'] = ((df['Total_Revolving_Bal'] == 0) & (df['Contacts_Count_12_mon'] >= 3)).astype(int)

# Сохранение датафрейма в CSV без лишней колонки с индексами
df.to_csv("bank_churners_clean.csv", index=False)

print(df.select_dtypes(include=['string', 'object']))