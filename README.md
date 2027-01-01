# Turtlebot TX2

Двухколёсный домашний робот на Jetson TX2 и ESP32. ROS 2 строит карту по данным LD19 и энкодеров. Из браузера можно отправить робота к выбранной точке, обозначить запретные зоны или управлять колёсами вручную.

[**Открыть руководство по веб-интерфейсу**](docs/wiki/Home.md) · [Первый запуск](docs/autonomy.md#первый-запуск) · [SolidWorks](docs/Turtlebot-SolidWorks.md)

[![Панель Turtlebot с демонстрационной картой](docs/images/ride.png)](docs/wiki/Home.md)

## Что нового

| Задача | Где искать |
| --- | --- |
| Построить карту, задать направление, обвести ковёр | [Карта и разметка](docs/wiki/Navigation.md) |
| Проверить джойстик, уставку и скорости колёс | [Пульт и PID](docs/wiki/Control.md) |
| Назначить «Стоп», найти робота, проверить пробег и заряд | [Настройки и история](docs/wiki/Settings.md) |
| Сравнить кадр камеры с маской препятствий | [Зрение и симуляция](docs/wiki/Vision.md) |
| Проверить локализацию, откат и модели MuJoCo | [Навигация и тесты](docs/autonomy.md) |
| Обновить ESP32 через Jetson | [Прошивка и UART2](src/mcu/README.md) |

## Конструкция

[Схема соединений](pics/connection_scheme.jpg) · [Сборки TX2 и NX](3d_models/) · [Вся Wiki](docs/wiki/Index.md) · [Компоненты](docs/wiki/BOM.md) · [Сборка](docs/wiki/Assembly.md)

|**Общий вид**|**Внутри робота**|**Вид снизу**|
|------------------------------------------|-----------------------------|-----------------------------|
|<a href="pics/v2_case/front_scheme.png"><img src="pics/v2_case/front_scheme.png" width="400" alt="Robot front view" /></a>|<a href="pics/v2_case/inside_scheme.png"><img src="pics/v2_case/inside_scheme.png" width="400" alt="Robot front view" /></a>|<a href="pics/v2_case/bot_scheme.png"><img src="pics/v2_case/bot_scheme.png" width="400" alt="Robot front view" /></a>|

Разработка 2х колёсного робота по типу turtlebot. [В рамках курса ROS2 — Введение в робототехнику](https://stepik.org/course/221157/promo#toc)

[![](pics/getsitecontrol__convert-video-to-gif__free.gif)](https://333brain333.github.io/turtle-rex-runner/)
