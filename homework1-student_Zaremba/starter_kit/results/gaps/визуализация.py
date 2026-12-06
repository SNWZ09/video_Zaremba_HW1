#импорт матплотлиб для визуализации
import matplotlib.pyplot as plt

gaps = [0, 5, 10, 15, 20, 25, 30]

#тут костыль(
#к сожалению, не знаю, как нормально иимпортировать данные из json,
#поэтому введу ручками
errors = [0, 0, 0, 1, 1, 2, 2]
entries = [2, 2, 2, 1, 1, 1, 1]
exits = [1, 1, 1, 1, 1, 0, 0]

#задаем правильное количество входов и выходов
expected_entered = 2
expected_exited = 1

#делаем таблицу
print('длина пропуска --- входы --- выходы --- суммарная ошибка')
print('_' * 50)
for gap, entries_count, exits_count in zip(gaps, entries, exits):
    error = abs(entries_count - expected_entered) + abs(exits_count - expected_exited)
    print(f'{gap} ------------------- {entries_count} --------- {exits_count} --------- {error}')

#делаем график
plt.figure(figsize=(8, 5))

plt.plot(gaps, errors)

plt.xlabel('Длина пропуска')
plt.ylabel('Суммарная ошибка подсчёта')

plt.title('Влияние пропусков измерений на подсчёт')

plt.xticks(gaps)
plt.yticks([0, 1, 2])

plt.grid(True)
plt.tight_layout()

plt.savefig('визуализация.png')

plt.show()