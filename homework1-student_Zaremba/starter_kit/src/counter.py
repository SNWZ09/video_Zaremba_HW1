from __future__ import annotations

from collections.abc import Iterable


class LineCounter:
    """Считать входы и выходы через конечный отрезок start → end.

    start, end — координаты концов в пикселях. entry_direction задаёт вход:
    "negative_to_positive" или "positive_to_negative" по знаку векторного
    произведения (end - start) и (center - start). Для горизонтальной линии
    слева направо первое значение соответствует движению сверху вниз.
    initial_occupancy — начальная заполненность. Создайте открытые счётчики
    entered и exited; начальное значение обоих равно нулю.
    """

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        entry_direction: str = "negative_to_positive",
        initial_occupancy: int = 0,
    ) -> None:
        # todo(student): проверьте параметры, создайте историю и счётчики.
        #проверяем параметры
        #start и end должны иметь по две координаты
        if len(start) != 2:
            raise ValueError('start должен иметь две координаты')

        if len(end) != 2:
            raise ValueError('end должен иметь две координаты')

        #так же, проверка, что начало и конец не совпадают по координатам
        if start[0] == end[0] and start[1] == end[1]:
            raise ValueError('начало и конец не должны совпадать')

        #проверяем значение entry_direction
        if entry_direction not in ('negative_to_positive', 'positive_to_negative'):
            raise ValueError('недопустимое направление')

        #сохраняем параметры
        self.start = start
        self.end = end
        self.entry_direction = entry_direction
        self.initial_occupancy = initial_occupancy

        #создаем счетчики
        self.entered = 0
        self.exited = 0

        #создаем историю в виде словаря айдишник-координаты и сторона, в которой находится линия (условно 200 - человек перед линией, -100 - человек пересек линию)
        self.history = {}

        #также нужно создать множество, в котором будут уже учтенные айдишники
        #'Считайте каждое направление не более одного раза для одного ID.' по заданию (из observe)
        self.counted = set()

        

    @property
    def current(self) -> int:
        """Вернуть баланс initial_occupancy + entered - exited без обрезания."""
        # todo(student): вычислите баланс пересечений.
        
        return self.initial_occupancy + self.entered - self.exited 

    def observe(self, track_id: int, center: Iterable[float], measured: bool = True) -> str | None:
        """Принять центр трека и вернуть "entered", "exited" либо None.

        measured=False означает прогноз: он не подтверждает пересечение.
        Считайте каждое направление не более одного раза для одного ID.
        Точка точно на линии не должна стирать последнее положение вне неё.
        """
        # todo(student): пересечение отрезка, направление и защита от повторов.
        #сначала сразу проверим на прогноз
        #'measured=False означает прогноз: он не подтверждает пересечение.'
        if not measured:
            return None

        #получаем координаты начала и конца
        start_x, start_y = self.start
        end_x, end_y = self.end

        #получаем центр человека
        center_x, center_y = center

        #смотрим направление линии
        #из описания класса '"negative_to_positive" или "positive_to_negative" по знаку векторного произведения (end - start) и (center - start).'
        final_x = end_x - start_x
        final_y = end_y - start_y
        line = final_x * (center_y - start_y) - final_y * (center_x - start_x)

        #получается, что если человек выше линии - значение будет отрицательное
        #если ниже - положительное
        #если 0 - человек на линии
        if line == 0:
            return None

        #теперь смотрим, впервые ли объект находится не налинии
        #если впервые - запоминаем положение человека и то, по какую сторону линии он находится
        if track_id not in self.history:
            self.history[track_id] = (center_x, center_y, line)

            #тк нам нужно сравнить прошлое и текущее положения человека, а в данном случае это сделать невозможно
            #просто возвращаем None
            return None

        #получаем прошлые координаты
        old_x, old_y, old_line = self.history[track_id]

        #и сохраняем новое положение
        self.history[track_id] = (center_x, center_y, line)

        #и теперь сравниваем line (есть ли пересечение)
        #если old_line и line оба больше или меньше 0 - пересечения не произошло
        if old_line < 0 and line < 0:
            return None

        if old_line > 0 and line > 0:
            return None

        #тк в техникал гайд написано 'Проверяйте пересечение конечного отрезка, а не его бесконечного продолжения.'
        #нам нужно узнать как центр человека изменился по координатам между наблюдениями
        x_changed = center_x - old_x
        y_changed = center_y - old_y

        #теперь с помощьтю той же формулы, что и в вычислении направления линии, узнаем
        #проходит ли линия поперек пути человека
        start_line_person = x_changed * (start_y - old_y) - y_changed * (start_x - old_x)
        end_line_person = x_changed * (end_y - old_y) - y_changed * (end_x - old_x)

        #если оба значения больше нуля - человек пересек линию 'вне отрезка'
        if start_line_person > 0 and end_line_person > 0:
            return None

        #если оба значения меньше нуля - человек так же пересек линию 'вне отрезка'
        if start_line_person < 0 and end_line_person < 0:
            return None

        #после предусмотрения бесконечного продолжения - возвращаемся к old_line
        #если после всех этих проверок оказалось, что old_line < 0, а line > 0 - присваеваем направление negative_to_positive
        if old_line < 0:
            direction = 'negative_to_positive'

        else:
            direction = 'positive_to_negative'


        #если значение направления равно entry_direction из LineCounter, то присваеваем статус entered, иначе - exited
        if direction == self.entry_direction:
            status = 'entered'

        else:
            status = 'exited'

        #теперь учесть пункт 'Считайте каждое направление не более одного раза для одного ID.' по заданию (из observe)
        #нужно проверить, есть ли в множестве уже такой статус для такого айдишника
        if (track_id, status) in self.counted:
            return None

        #если такой пары нет - записываем ее в множество
        self.counted.add((track_id, status))

        #обновляем счетчики
        if status == 'entered':
            self.entered += 1

        else:
            self.exited += 1

        return status