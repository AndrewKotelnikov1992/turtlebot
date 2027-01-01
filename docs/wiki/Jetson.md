> Для версии TX2 с навигацией см. [5. Веб-интерфейс](Home.md). В этой версии откройте HTTP на порту 80 и введите код сопряжения. Ниже описана установка исходного релиза.

### Сравнительная таблица вычислителей для turtlebot
| Характеристика | Raspberry Pi 4 | Raspberry Pi 5 | Jetson TX2 | Jetson Xavier NX | Jetson Orin NX (16GB) |
|---|---|---|---|---|---|
| ИИ-производительность | < 1 TOPS | ~1–2 TOPS* | 1.3 TFLOPS | 21 TOPS | 100–157 TOPS |
| Архитектура GPU | VideoCore VI | VideoCore VII | 256-core Pascal | 384-core Volta + 48 Tensor | 1024-core Ampere + 32 Tensor |
| RAM (максимум) | 8 GB LPDDR4 | 8 GB LPDDR4X | 8 GB LPDDR4 | 16 GB LPDDR4x | 16 GB LPDDR5 |
| Пропускная способность памяти | ~4 GB/s | ~15 GB/s | 59.7 GB/s | 51.2 GB/s | 102.4 GB/s |
| Локальные LLM | Непригодно | Модели 1–2B CPU | Непригодно | Модели 3–7B, квант. | Модели 7B+, высокий FPS |
| Работа в ROS2 | Базовая навигация | Навигация + скрипты | Устаревший стек | Отличная + SLAM/Vision | Максимальная + надуровни AI |
| Энергопотребление | ~5–7 W | ~5–12 W | ~7.5–15 W | ~10–15 W | ~10–25 W |
| Статус платформы | Бюджетная база | Свежая база CPU | Устарел, EOL | Заменяется на Orin | Флагман сегмента |

### Первоначальная настройка
#### Сеть
Для первоначальной настройки проще всего подключить монитор и клавиатуру к Jetson для настройки сети. После настройки сети, монитор и кавиатура больше не понадобятся.<br>

Подключите Jetson к wifi сети командой `sudo nmcli d wifi connect "wifi_name" password "12345678"`.  Если подключение не удаётся, просканируйте список доступных wifi сетей `sudo nmcli d wifi list`, после этого повторно выполните подключение, если сеть есть в перечне доступных сетей.<br>
Затем настройте у подклчючённой сети автоподключение `sudo nmcli c modify wifi_name connection.autoconnect yes`

#### Имя устройства
|Имя устройства|turtlebot|
|-|-|
|Пользователь|на ваше усмотрение|<br>

Для настройки имени устройства:
1. установите новое имя `sudo hostnamectl set-hostname <новое_имя_хоста>`<br>
2. обновите файл /etc/hosts: Откройте файл редактором (например, nano) `sudo nano /etc/hosts`, замените старое имя хоста на новое в строке, начинающейся с 127.0.1.1.



### Удобный способ узнать IP адрес wifi сети turtlebot
C Ubuntu выполните команду `ping turtlebot.local`, при работающем avahi-daemon на turtlebot и на вашем компьютере, будет выведен ip адрес устройства

### Установка аудиокарты
У меня внешняя USB-аудиокарта (поз. 4 на схеме подключения) не заработала сходу, я проделал следующие шаги для настройки:
1. принудительно установить драйвер аудиокарты `sudo modprobe snd-usb-audio`
2. открыть файл `sudo nano /etc/modprobe.d/alsa-base.conf`, закоментировать строку `options snd-usb-audio index=-2`. И после неё сразу добавить строку `options snd-usb-audio index=1,2 vid=0x046d,0x1b3f pid=0x082d,0x2008`.  vid и pid можно найти в выводе команды lsusb. В команде моей указано два индекса, т.к. я сразу настраиваю индексы и для usb камеры (поз. 3 на [0. Схемы подключения & компонентов](Wiring.md)). Её vid и pid также узнал через lsusb.
3. открыть файл `sudo nano /etc/asound.conf`, заменить всё в файле на строки:
```
pcm.!default {
    type plug
    slave.pcm "hw:2,0"
}

ctl.!default {
    type hw
    card 2
}
```
4. перезагрузить `sudo reboot`
5. открыть микшер звука, проверить, чтобы уровни звука были не 0, и не стояли MM внизу столбцов (это mute). Чтобы размьютить - нажать m на клавиатуре. ![](../../pics/alsamixer.png)
6. после натройки увровни сигналов сохраните настроки `sudo alsactl store`
7. проверка, что всё заработало - `sudo speaker-test -D hw:2,0 -c 2 -twav` - должна быть фраза "Front left".

P.S.
Если вы захотите загрузить музыку на робота и запустить воспроизведение, установите плеер
```
sudo add-apt-repository universe
sudo apt update
sudo apt install mpv
mpv --no-video music.flac
```


### Проверка работы USB WEB камеры
Чтобы просто проверить, что изображение с камеры доступно:
1. скачайте [go2rtc для arm64](https://github.com/AlexxIT/go2rtc/releases/download/v1.9.14/go2rtc_linux_arm64) на turtlebot
2. сделайте файл исполняемым `sudo chmod +x ./go2rtc_linux_arm`
3. добавьте текущего пользователя в группу  video `sudo usermod -aG video,audio $USER`
4. закройте и откройте терминал заново (обновятся права для текущего пользователя)
5. запустите `./go2rtc_linux_arm`
6. с телефона/ноутбука откройте в браузере `192.168.10.1:1984`, предварительно узнав ip адрес вашего turtlebot в вашей сети
7. перейдите в ![](../../pics/go2rtc_config.png) config, вставьте строки:
```
streams:
  webcam:
    - exec:ffmpeg -f v4l2 -input_format mjpeg -i /dev/video0 -c:v copy -f mjpeg -
```
8. нажмите save&restart
9. перейдите в go2rtc
10. нажмите stream на появившейся webcam
11. у вас должно показываться изображение с камеры

### Установка версии с навигацией

1. В [GitHub Actions](https://github.com/AndrewKotelnikov1992/turtlebot/actions/workflows/release-artifact.yml) выберите успешную сборку Build release artifact для нужного коммита main. Войдите в GitHub и скачайте артефакт `release_<commit_sha>`. Если скачанный архив содержит ещё один ZIP, извлеките внутренний архив. В корне установочного архива должны лежать `install.sh` и каталог `docker`.
2. Перенесите установочный архив на Jetson. Распакуйте его в отдельный каталог командой `unzip release_<commit_sha>.zip -d release_<commit_sha>`, подставив идентификатор коммита.
3. Остановите робота, сохраните карту и настройки. Проверьте содержимое скрипта. В каталоге с `install.sh` выполните `sudo bash install.sh`. Установка меняет системные службы.
4. Проверьте совместимость прошивки ESP32 и откройте [веб-интерфейс](Home.md).

<details>
<summary>Прежний релиз с интерфейсом на порту 8000</summary>

1. Зайди на [архив релизов исходного проекта](https://github.com/333brain333/turtlebot/releases), у самого последнего скачай архив с названием release_<commit_sha>.zip.
2. Скопируй архив на turtlebot в папку пользователя /home/your_user/
3. Разархивируй `unzip release_<commit_sha>.zip`, можно удалить архив `rm release_<commit_sha>.zip`
4. Перейди в папку `cd release_<commit_sha>`
5. Запусти установку `sudo ./install.sh`
6. В случае успешной уставноки увидишь
```bash
[install] Starting turtlebot ECU install
[install] Configuring poweroff permission for agrodroid
[install] Poweroff permission OK
[install] Stopping services: tb_ecu_web.service tb_go2rtc.service tb_on_powerup.service tb_on_shutdown.service
[install] Installing service files
[install] Reloading systemd
[install] Starting services: tb_ecu_web.service tb_go2rtc.service tb_on_powerup.service tb_on_s
hutdown.service
[install] Done<br>
```
7. Для исходного релиза откройте `http://turtlebot.local:8000`. Для новой панели используйте [5. Веб-интерфейс](Home.md).

</details>
