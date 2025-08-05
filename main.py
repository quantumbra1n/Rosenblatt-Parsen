from abc import ABC, abstractmethod
from tkinter import *
import math
import numpy as np
import matplotlib.pyplot as plt


#  Определим интерфейс для любой случайной величины
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class RandomVariable(ABC):
    @abstractmethod
    def pdf(self, x):  # вычисление значения плотности вероятности в точке x
        pass

    @abstractmethod
    def cdf(self, x):  # вычисление значения интегральной функции распределения в точке x
        pass

    @abstractmethod
    def quantile(self, alpha):  # вычисление квантиля уровня alpha
        pass


#  Класс нормальной случайной величины с параметра сдвига location и параметром масштаба scale
class NormalRandomVariable(RandomVariable):
    def __init__(self, location=0, scale=1) -> None:
        super().__init__()
        self.location = location
        self.scale = scale

    def pdf(self, x):
        z = (x - self.location) / self.scale
        return math.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * self.scale)

    def cdf(self, x):
        z = (x - self.location) / self.scale
        if z <= 0:
            return 0.852 * math.exp(-math.pow((-z + 1.5774) / 2.0637, 2.34))
        return 1 - 0.852 * math.exp(-math.pow((z + 1.5774) / 2.0637, 2.34))

    def quantile(self, alpha):
        return self.location + 4.91 * self.scale * (math.pow(alpha, 0.14) - math.pow(1 - alpha, 0.14))


#  Определим интерфейс для генератора псевдослучайных величин
class RandomNumberGenerator(ABC):
    def __init__(self, random_variable: RandomVariable):  # принимает ссылку на случйаную величину
        self.random_variable = random_variable

    @abstractmethod
    def get(self, N):  # возвращает выборку объема N
        pass


#  Простой генератор псевдослучайных величин.
#  Используя выборку из равномерного распределения [0,1], получает выборку,
#  подчиняющий требуемому распределению (метод обратного преобразования случайных величин)
class SimpleRandomNumberGenerator(RandomNumberGenerator):
    def __init__(self, random_variable: RandomVariable):
        super().__init__(random_variable)

    def get(self, N):
        us = np.random.uniform(0, 1, N)
        return np.vectorize(self.random_variable.quantile)(us)


#  ==========

#  Класс для всех оценок
class Estimation(ABC):
    def __init__(self, sample):
        self.sample = sample


#  Реализуем класс - эмпирическая функция распределения.
class EDF(Estimation):
    def heaviside_function(x):
        if x > 0:
            return 1
        else:
            return 0

    def value(self, x):
        return np.mean(np.vectorize(EDF.heaviside_function)(x - self.sample))


# =======


# Класс "Непараметрическая случайная величина"
class SmoothedRandomVariable(RandomVariable, Estimation):

    def _k(x):
        if abs(x) <= 1:
            return 0.75 * (1 - x * x)
        else:
            return 0

    def _K(x):
        if x < -1:
            return 0
        elif -1 <= x < 1:
            return 0.5 + 0.75 * (x - x ** 3 / 3)
        else:
            return 1

    def __init__(self, sample, h):
        super().__init__(sample)
        self.h = h

    def pdf(self, x):  # вычисляет оценку Розенблатта-Парзена
        return np.mean([SmoothedRandomVariable._k((x - y) / self.h) for y in self.sample]) / self.h

    def cdf(self, x):  # сглаженную эмпирическую оценку функции распределения
        return np.mean([SmoothedRandomVariable._K((x - y) / self.h) for y in self.sample])

    def quantile(self, alpha):
        raise NotImplementedError


# ====


#  Класс, вычисляющий гистограмму
class Histogram(Estimation):
    class Interval:
        def __init__(self, a, b):
            self.a = a
            self.b = b

        def is_in(self, x):
            return x >= self.a and x <= self.b

        def __repr__(self):
            return f'({self.a}, {self.b})'

    def __init__(self, sample, m):
        #super().__init__(sample)
        self.sample = sample
        self.m = m

        self.init_intervals()

    def init_intervals(self):
        left_boundary_of_intervals = np.linspace(np.min(self.sample), np.max(self.sample), self.m + 1)[:-1]
        right_boundary_of_intervals = np.concatenate((left_boundary_of_intervals[1:], [np.max(self.sample)]))

        self.intervals = [Histogram.Interval(a, b) for a, b in
                          zip(left_boundary_of_intervals, right_boundary_of_intervals)]

        self.sub_interval_width = right_boundary_of_intervals[0] - left_boundary_of_intervals[0]

    def get_interval(self, x):
        for i in self.intervals:
            if i.is_in(x):
                return i
        return None

    def get_sample_by_interval(self, interval):
        return np.array(list(filter(lambda x: interval.is_in(x), self.sample)))

    def value(self, x):
        return len(self.get_sample_by_interval(self.get_interval(x))) / (self.sub_interval_width * len(self.sample))


# Формула позиционирования окна по центру экрана
def center_position(win, w, h):
    win.geometry(f"{w}x{h}+{(win.winfo_screenwidth() - w) // 2}+{(win.winfo_screenheight() - h) // 2}")


#  Функция для рисования графика
def plot(ax, xs, ys, colors):
    for x, y, c in zip(xs, ys, colors):
        ax.plot(x, y, c)
    #plt.show()


# Рисуем графики
def draw_grafics():
    # Инициализируем графики
    fig = Figure(figsize=(6, 6))
    ax1 = fig.add_subplot(2, 1, 1)  # График серий и экспериментов подбрасываний монетки
    ax2 = fig.add_subplot(2, 1, 2)  # График ошибки

    location = LOCATION.get()
    scale = SCALE.get()
    bandwidth = BANDWITH.get()
    N = N_VAR.get()
    m = M_VAR.get()

    #  Создаем объект случайной величины и на его базе генератор
    rv = NormalRandomVariable(int(LOCATION.get()), int(SCALE.get()))
    generator = SimpleRandomNumberGenerator(rv)

    #  Генерируем выборку из нормального распределения с заданными параметрами и объемом.
    sample = generator.get(int(N_VAR.get()))

    # График в окне приложения
    canvas = FigureCanvasTkAgg(fig, master=root)

    # Создаем сетку по оси x для рисования графиков.
    M = 100
    X = np.linspace(np.min(sample), np.max(sample), M)

    # Получаем узлы, через которые проходит истинная функция распределения, и на базе них рисуем график функции.
    Y_truth = np.vectorize(rv.cdf)(X)
    #plot([X], [Y_truth], ['r'])

    # Вычисляем значения эмпирической функции распределения и рисуем грфик функции (синий цвет).
    edf = EDF(sample)
    Y_edf = np.vectorize(edf.value)(X)
    #plot([X] * 2, [Y_truth, Y_edf], ['r', 'b'])

    # Построим две оценки функции распределения
    srv = SmoothedRandomVariable(sample, bandwidth)
    Y_kernel = np.vectorize(srv.cdf)(X)



    # Посчитаем истинне значения плотности на нашем интервале.
    P_1 = np.vectorize(rv.pdf)(X)

    # Оценим гистограмму
    hist = Histogram(sample, m)
    P_2 = np.vectorize(hist.value)(X)

    # Построим два графика: истинную плотность и гистограмму.
    #plot([X] * 2, [P_1, P_2], ['r', 'b'])

    # Вычислим значения оценки плотности Розенблатта-Парзена.
    P_3 = np.vectorize(srv.pdf)(X)

    if CheckEmpirF.get() and CheckRosenBlatt.get():
        plot(ax1, [X] * 3, [Y_truth, Y_edf, Y_kernel], ['r', 'b', 'g'])
        plot(ax2, [X] * 3, [P_1, P_2, P_3], ['r', 'b', 'g'])
    elif CheckEmpirF.get():
        plot(ax1, [X] * 3, [Y_truth, Y_edf], ['r', 'b'])
        plot(ax2, [X] * 3, [P_1, P_2], ['r', 'b'])
    elif CheckRosenBlatt.get():
        plot(ax1, [X] * 3, [Y_truth, Y_kernel], ['r', 'g'])
        plot(ax2, [X] * 3, [P_1, P_3], ['r', 'g'])
    else:
        plot(ax1, [X] * 3, [Y_truth], ['r'])
        plot(ax2, [X] * 3, [P_1], ['r'])

    # Рисуем все графики (гистограммы)

    canvas.get_tk_widget().place(x=0, y=0)  # Размещаем графики в окне

#  =======

# СОЗДАНИЕ И НАСТРОЙКА ОКНА
root = Tk()

# Название окна
root.title('Непараметрические оценки функции распределения и ее производных')

# Запрещаем изменение размера окна
root.resizable(False, False)

# Определяем размеры экрана и позиционируем по центру
center_position(root, 920, 620)

#  МЕТКИ ВВОД И МЕТАПЕРЕМЕННЫЕ

#  Простая форма для ввода параметров нормального распределения и объема выборки.
LOCATION = IntVar()
SCALE = IntVar()
N_VAR = IntVar()
BANDWITH = DoubleVar()  # Значение параметра размытости
M_VAR = IntVar()  # Количество подинтервалов


l1 = Label(text="location = ")
l1.place(x=720, y=2)

entryLoc = Entry(textvariable=LOCATION)
entryLoc.place(x=780, y=3)

l2 = Label(text="scale = ")
l2.place(x=737, y=27)

entryScale = Entry(textvariable=SCALE)
entryScale.delete(0, END)
entryScale.insert(0, '1')
entryScale.place(x=780, y=28)

l3 = Label(text="Объем выборки N = ")
l3.place(x=660, y=54)

entryN = Entry(textvariable=N_VAR)
entryN.delete(0, END)
entryN.insert(0, '100')
entryN.place(x=780, y=55)

l3 = Label(text="Параметр размытости = ")
l3.place(x=638, y=80)

entryH = Entry(textvariable=BANDWITH)
entryH.delete(0, END)
entryH.insert(0, '0.5')
entryH.place(x=780, y=81)

l3 = Label(text="Количество подинтервалов M = ")
l3.place(x=600, y=105)

entryM = Entry(textvariable=M_VAR)
entryM.delete(0, END)
entryM.insert(0, '20')
entryM.place(x=780, y=106)

CheckEmpirF = BooleanVar()
CheckRosenBlatt = BooleanVar()

c1 = Checkbutton(text='Эмпирическая функция распределения', variable=CheckEmpirF)
c1.place(x=620, y=140)
c1 = Checkbutton(text='Ядерная оценка плотности Розенблатта-Парзена', variable=CheckRosenBlatt)
c1.place(x=620, y=170)


btnCompute = Button(text="Построить графики", width=20, height=2, command=draw_grafics)
btnCompute.place(x=700, y=220)

root.mainloop()

