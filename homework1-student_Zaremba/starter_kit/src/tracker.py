from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .data import Detection

#импортируем библиотеки для вычисления расстояний и назначения пар
import numpy as np
from scipy.optimize import linear_sum_assignment

#импортируем фильтр, чтобы каждый трек мог сам прогнозировать и уточнять движение
from .kalman import KalmanCV


@dataclass(frozen=True)
class TrackView:
    """Состояние трека для счётчика, записи CSV и визуализации.

    bbox — (x, y, width, height), center — (cx, cy), координаты в пикселях.
    source — "measurement" или "prediction"; confirmed — подтверждён ли трек.
    missed — число последовательных пропусков; recovered — вернулось ли
    измерение после пропуска именно в текущем кадре.
    """

    track_id: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    source: str
    confirmed: bool
    missed: int
    recovered: bool = False


class MultiObjectTracker:
    """Сопровождать объекты по центрам обнаружений.

    Параметры
    ----------
    min_hits : int
        Число успешных наблюдений для подтверждения трека, включая первое.
    max_missed : int
        Допустимое число последовательных кадров без измерения.
        Удаляйте трек, когда missed становится больше max_missed.
    max_distance : float
        Максимальное расстояние между прогнозом и измерением в пикселях.
    process_var, measurement_var : float
        Параметры фильтра Калмана.
    """

    def __init__(
        self,
        min_hits: int = 3,
        max_missed: int = 15,
        max_distance: float = 80.0,
        process_var: float = 25.0,
        measurement_var: float = 36.0,
    ) -> None:
        # todo(student): проверьте и сохраните параметры, создайте треки и счётчик ID.
        
        #проверяем параметры
        #если что-то не так - выбрасываем ошибку
        
        if min_hits < 1:
            raise ValueError('min_hits должен быть не меньше 1')

        if max_missed < 0:
                    raise ValueError('max_missed должен быть не меньше 0')

        if max_distance <= 0:
                    raise ValueError('max_distance должен быть больше  0')

        if process_var < 0:
                    raise ValueError('process_var должен быть не меньше 0')

        if measurement_var < 0:
                    raise ValueError('measurement_var должен быть не меньше 0')


        #сохраняем параметры
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.max_distance = max_distance
        self.process_var = process_var
        self.measurement_var = measurement_var

        #создаем треки
        self.tracks = []
        
        #создаем счетчик id
        self.next_id = 1



   
    def step(self, detections: Iterable[Detection], dt: float = 1.0) -> list[TrackView]:
        """Обработать один кадр и вернуть все активные треки, включая прогнозы.

        detections — обнаружения текущего кадра; пустой список означает пропуск.
        dt — число кадров с прошлого шага. Каждое измерение сопоставляется
        не более чем одному треку. ID удалённых треков не используйте повторно.
        """
        # todo(student): прогноз, сопоставление, обновление, создание и удаление.
        
        #в уроке 'Урок 4. Фильтр Калмана: прогноз, измерение и коррекция' написано: 
        #Использование в трекере выглядит так: в начале кадра вызывается predict(),
        #прогноз участвует в ассоциации, а затем для назначенной детекции вызывается 
        # update(). Неназначенный трек сохраняет прогноз и увеличенную ковариацию.
        #так же, беру код из 'Урок 5. Ассоциация наблюдений и оценивание трекинга'

        #превращаем детекции в список
        detections = list(detections)

        #перебираем каждый трек и делаем предикт на текущий каждр + сбрасываем параметр восстановления, 
        #чтобы не было ситуаций 'измерение пропало-вернулось-есть (а значение все равно "вернулось")'
        for track in self.tracks:
                track['kalman'].predict(dt)
                track['recovered'] = False

        #создаем множество для индексов треков с измерениями
        tracks_index = set()

        #и множество для индексов измерений
        detections_index = set()

        #сопоставляем треки и измерения
        #большую часть кода взял из 'Урок 5. Ассоциация наблюдений и оценивание трекинга' (mahalanobis_cost и assign)
        if self.tracks and detections:

            #создаем таблицу сопоставлений
            cost = np.full((len(self.tracks), len(detections)), np.inf)

            #перебираем треки
            for i, track in enumerate(self.tracks): 

                #для каждого трека перебираем все изменения
                for j, detection in enumerate(detections):

                    #получаем фильтр и сохраняем его
                    kalman = track['kalman'] 

                    #превращаем центр в массив
                    z = np.asarray(detection.center, dtype=float) 

                    #вычисляем невязку и ковариацию
                    innovation = z - kalman.H @ kalman.x
                    S = kalman.H @ kalman.P @ kalman.H.T + kalman.R 

                    #вычисляем квадрат расстояния Махаланобиса (стоимость)
                    value = float(innovation.T @ np.linalg.solve(S, innovation))

                    #и обычное расстояние между прог. центром и измеренным
                    distance = np.linalg.norm(innovation)

                    #проверяем, достаточно ли близко измерение к прогнозу
                    if distance <= self.max_distance: 
                        cost[i, j] = value 

            #создаем массив, в котором будут находиться булин значения разрешенных и запрещенных пар
            #заменяем бесконечности большим числом 
            allowed = np.isfinite(cost) 
            costs = np.where(allowed, cost, 1e6) 

            #выбираем пары с минимальной стоимостью
            rows, columns = linear_sum_assignment(costs)

            #соединяем элементы массивов попарно
            for i, j in zip(rows, columns):

                #если пара запрещена - не обновляем трек
                if not allowed[i, j]: 
                    continue 

                #получаем трек и измерение
                track = self.tracks[i]
                detection = detections[j] 

                #тут код уже не из уроков
                #сначала мы смотрим на пропуски 
                #если они были - ставим True в recovered
                if track['missed'] > 0:
                      track['recovered'] = True
                else:
                      track['recovered'] = False

                #исправляем прогноз филттра, учитывая координаты с камеры
                track['kalman'].update(detection.center) 

                #обновляем ширину и высоту рамки
                track['width'] = detection.width 
                track['height'] = detection.height 

                #увеличиваем число успешных наблюдейний
                track['hits'] += 1 

                #сбрасываем число пропусков
                track['missed'] = 0 

                #добавляем индекс трека в множество tracks_index и индекс измерения в множество detections_index
                tracks_index.add(i) 
                detections_index.add(j) 

        #теперь код из урока 'Урок 2. Multi-Object Tracking и жизненный цикл трека'
        #перебираем существующие треки
        for i, track in enumerate(self.tracks): 
            if i not in tracks_index: 

                #если у трека нет индекса в tracks_index, значит на кадре трек остался без измерения
                #обновляем счетчик пропусков
                track['missed'] += 1 

        #создаем новый список, где будут только треки с количеством пропусков <= максимальному количеству пропусков
        self.tracks = [track for track in self.tracks if track['missed'] <= self.max_missed] 

        #теперь нужно создать новый трек
        #сначала мы перебираем все измерения с индексами
        for j, detection in enumerate(detections): 

            #потом смотрим, осталось ли измерение без трека
            if j not in detections_index: 

                #если да - создаем новый трек (добавляем ему айди, фильтр, ширину, высоту, наблюдения и тд)
                #тут, к сожалению, не справился без помощи ИИ
                #прошу прощения
                #почему-то, абсолюнтно не понимал, как это сделать (а именно, написать строчку про фильтр)
                self.tracks.append({ 
                    'track_id': self.next_id, 
                    'kalman': KalmanCV(detection.center, self.process_var, self.measurement_var), 
                    'width': detection.width, 
                    'height': detection.height, 
                    'hits': 1,
                    'missed': 0,
                    'recovered': False, 
                }) 

                #и увеличиваем следующий свободный айдишник на +1
                self.next_id += 1 

        #подготавливаем результат трекера
        #создаем пустой список 
        result = [] 

        #перебираем все треки после обновления, удаления и создания
        for track in self.tracks: 

            #берем центр из фильтра
            cx, cy = track['kalman'].center 

            #ширину и высоту рамки
            width = track['width'] 
            height = track['height'] 

            #прошу прощения, тут тоже воспользовался ИИ, так как не очень понимал, как реализовать требование
            #'bbox — (x, y, width, height), center — (cx, cy), координаты в пикселях.' и 'левый верхний угол `(x, y)`'
            bbox = (cx - width / 2, cy - height / 2, width, height)

            #если пропуски = 0, источник = измерение, иначе - прогноз
            #'source — "measurement" или "prediction"'
            if track['missed'] == 0:
                  source = 'measurement'
            else:
                  source = 'prediction'

            #создаем TrackView и добавляем туда результаты
            result.append(TrackView( 
                track_id=track['track_id'], 
                bbox=bbox, 
                center=(cx, cy),
                source=source, 

                #тк confirmed = bool, делаем проверку на минимальное количчество наблюдений 
                confirmed=track['hits'] >= self.min_hits, 
                missed=track['missed'], 
                recovered=track['recovered'], 
            ))

        return result
    