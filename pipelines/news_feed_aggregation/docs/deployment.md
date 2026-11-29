# Деплой City Crime Radar

Карта доступна на [citycrimeradar.online](https://citycrimeradar.online/). Домен зарегистрирован в GoDaddy. Caddy на виртуальной машине Google Compute Engine обслуживает карту и n8n по двум отдельным именам.

| Параметр | Значение |
|---|---|
| Проект Google Cloud | `webhook-dialog` |
| ВМ и зона | `instance-20261124-070011`, `us-west1-a` |
| Статический IPv4 | `35.212.232.34`, ресурс `citycrimeradar-ip` |
| Пользователь SSH | `al_dzhumurat` |
| Docker Compose на ВМ | `~/n8n/docker-compose.yml` |
| Публичный каталог карты на ВМ | `~/n8n/citycrimeradar-site/` |
| Адрес n8n | `https://35.212.232.34.sslip.io` |

## 1. Подготовить виртуальную машину

1. В [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances?project=webhook-dialog) открой ВМ и проверь её состояние и внешний IPv4.
2. В **VPC network → IP addresses** проверь тип адреса. Если текущий IP временный, выбери **Promote to static IP address**, введи имя `citycrimeradar-ip` и нажми **Reserve**. Проверь, что адрес имеет тип **Static** и привязан к ВМ. [Документация Google Cloud](https://docs.cloud.google.com/vpc/docs/reserve-static-external-ip-address#promote-ephemeral)
3. Проверь входящие TCP `80` и `443` для этой ВМ в правилах VPC и в локальном файрволе, если он включён. Для публичного сайта эти порты должны быть доступны клиентам и центру сертификации. Прямой SSH используй через разрешённый для твоего адреса маршрут. [Правила VPC](https://docs.cloud.google.com/firewall/docs/using-firewalls)
4. Открой **SSH** в списке ВМ и при необходимости нажми **Authorize**. Для дальнейших запусков `deploy.py` нужен рабочий неинтерактивный SSH-доступ с локального компьютера. В доверенной браузерной сессии можно получить публичный ключ сервера для сверки или записи в отдельный локальный файл `known_hosts`.

```bash
# На ВМ через доверенную SSH-сессию
cat /etc/ssh/ssh_host_ed25519_key.pub
```

Строка в локальном `known_hosts` состоит из IP, типа ключа и полного публичного ключа. Если используешь отдельный файл или отдельный клиентский ключ, передай пути через `--known-hosts` и `--identity`. Закрытый ключ остаётся на локальной машине.

### Создать отдельный SSH-ключ для rsync

1. На локальном компьютере создай ключ Ed25519. Если файл с таким именем уже существует, используй его или выбери другое имя. При создании задай парольную фразу.

   ```bash
   install -d -m 700 ~/.ssh
   ssh-keygen -t ed25519 -a 64 -f ~/.ssh/citycrimeradar_deploy -C citycrimeradar-deploy
   ssh-add ~/.ssh/citycrimeradar_deploy
   cat ~/.ssh/citycrimeradar_deploy.pub
   ```

   `ssh-add` загружает ключ в локальный SSH-агент, чтобы `deploy.py` мог подключиться в пакетном режиме. Выполни его в сеансе с запущенным SSH-агентом и введи парольную фразу.

2. Открой доверенную браузерную SSH-сессию ВМ под пользователем `al_dzhumurat`. Если проект использует OS Login для управления ключами, добавь публичный ключ через OS Login с действующими правами этого пользователя. Если ВМ принимает ключи из `authorized_keys`, добавь туда одну строку из файла `.pub` и сохрани существующие записи.

   ```bash
   install -d -m 700 ~/.ssh
   touch ~/.ssh/authorized_keys
   chmod 600 ~/.ssh/authorized_keys
   nano ~/.ssh/authorized_keys
   ```

   Вставь отдельной строкой `restrict`, пробел и полное содержимое файла `citycrimeradar_deploy.pub`, начиная с `ssh-ed25519`. Опция `restrict` отключает перенаправление портов и интерактивный терминал для этого ключа. Удаление этой строки отзовёт доступ ключа.

3. Сохрани проверенный публичный ключ сервера в `~/.ssh/citycrimeradar_known_hosts` в формате, описанном выше. Затем локально проверь доступ теми же параметрами, которые использует скрипт:

   ```bash
   ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes \
     -o UserKnownHostsFile="$HOME/.ssh/citycrimeradar_known_hosts" \
     -i ~/.ssh/citycrimeradar_deploy al_dzhumurat@35.212.232.34 \
     'test -w ~/n8n/citycrimeradar-site && echo "SSH deploy access OK"'
   ```

## 2. Привязать домен в GoDaddy

1. Войди в аккаунт, в котором куплен домен, и открой **Domain → DNS → DNS Records**.
2. При использовании DNS-серверов GoDaddy отредактируй парковочную A-запись для `@`. Если такой записи нет, добавь её.

| Type | Name | Value | TTL |
|---|---|---|---|
| A | `@` | `35.212.232.34` | По умолчанию |

Проверь, что для корневого домена нет конфликтующих A/AAAA-записей. Текущая конфигурация обслуживает `citycrimeradar.online`. Для `www` потребуется отдельная запись DNS и соответствующий маршрут в Caddy. [Инструкция GoDaddy](https://www.godaddy.com/help/add-an-a-record-19238)

Проверь ответ авторитетного сервера и своего DNS-резолвера. Оба должны вернуть `35.212.232.34`. Если авторитетный сервер уже отдаёт новый IP, а резолвер ещё показывает парковочный IP, дождись истечения TTL старой записи.

```bash
dig +short citycrimeradar.online NS
dig +short @ns43.domaincontrol.com citycrimeradar.online A
dig +short citycrimeradar.online A
```

## 3. Настроить Caddy и HTTPS

В текущем окружении Caddy работает в Docker Compose вместе с n8n. Перед первым изменением сохрани копию `docker-compose.yml` и существующего Caddyfile, если он уже используется. На ВМ создай `~/n8n/citycrimeradar-site/` и файл `~/n8n/Caddyfile.citycrimeradar`:

```caddyfile
35.212.232.34.sslip.io {
    reverse_proxy n8n:5678
}

citycrimeradar.online {
    root * /srv/citycrimeradar
    file_server
}
```

В существующей секции `caddy` файла Compose укажи запуск через Caddyfile. Сохрани текущие настройки порта и том `caddy_data` для сертификатов, затем добавь два монтирования:

```yaml
    command: [caddy, run, --config, /etc/caddy/Caddyfile, --adapter, caddyfile]
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - caddy_data:/data
      - ./Caddyfile.citycrimeradar:/etc/caddy/Caddyfile:ro
      - ./citycrimeradar-site:/srv/citycrimeradar:ro
```

На ВМ проверь Compose и Caddyfile, затем примени изменения только к контейнеру Caddy:

```bash
cd ~/n8n
sudo docker compose config --quiet
sudo docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
sudo docker compose up -d --no-deps --pull never caddy
sudo docker compose logs --tail 50 caddy
```

Caddy получает и продлевает сертификат автоматически, когда DNS указывает на ВМ и порты доступны. Для проверки до публикации карты можно разместить временный `index.html` в каталоге сайта. [Автоматический HTTPS в Caddy](https://caddyserver.com/docs/automatic-https)

```bash
curl -I http://citycrimeradar.online/
curl -fI https://citycrimeradar.online/
curl -fsS https://35.212.232.34.sslip.io/healthz
```

HTTP должен перенаправлять на HTTPS. Пока в каталоге нет страницы, ответ HTTPS может быть `404` при уже рабочем сертификате. Для n8n ожидается `{"status":"ok"}`.

## 4. Подготовить экспорт и опубликовать карту

Команды ниже выполняются локально из корня репозитория. Чтобы собрать новую карту из последнего завершённого Gold-пакета Мехико, запусти генератор. Для уже готового экспорта этот шаг можно пропустить.

```bash
uv run -m pipelines.news_feed_aggregation.webapp.build_latest_map
```

Генератор печатает путь к `index.html`. Для `--input` возьми имя его родительской папки внутри `data/news_feed_aggregation/maps/mexico_city/`. Проверь экспорт локально перед публикацией. Для `rsync` нужен установленный клиент на локальной машине и бинарник на ВМ. По умолчанию скрипт использует `.local/share/citycrimeradar-rsync/usr/bin/rsync` на ВМ. Если установлен системный бинарник, передай `--remote-rsync /usr/bin/rsync`.

На новой Debian-ВМ с настроенными репозиториями пользовательскую копию `rsync` можно установить так:

```bash
install -d -m 700 ~/.local/share/citycrimeradar-rsync
cd ~/.local/share/citycrimeradar-rsync
apt-get download rsync
dpkg-deb -x rsync_*.deb .
./usr/bin/rsync --version
```

Перед деплоем запусти тесты. Без `--input` скрипт выбирает интерактивный экспорт Мехико с самым свежим временем изменения `index.html` и печатает имя папки перед отправкой:

```bash
uv run python -m unittest discover -s tests &&
uv run -m pipelines.news_feed_aggregation.webapp.deploy \
  --identity ~/.ssh/citycrimeradar_deploy \
  --known-hosts ~/.ssh/citycrimeradar_known_hosts
```

Чтобы закрепить конкретный экспорт, добавь `--input 2026_jun_nov_combined_20261127T121644536009Z`.

[Скрипт деплоя](../webapp/deploy.py) переносит полный экспорт во внутренний каталог `~/n8n/citycrimeradar-releases/<релиз>/export/`. После передачи он атомарно заменяет публичный `index.html` версией без внутренних путей в метаданных. Служебные JSON-файлы остаются в каталоге релиза.

Открой [карту](https://citycrimeradar.online/) и сравни счётчики с локальным экспортом. У приведённого пакета ожидаются **100 упоминаний и 45 мест**. Проверь, что `/manifest.json` возвращает `404`. Если перенос оборвался до замены страницы, повтори запуск с тем же `--input`. Для отката карты повторно опубликуй предыдущий экспорт.

## 5. Повторить релиз адаптивной карты от 27 ноября 2026

Если экспорт ещё не собран, из корня репозитория запусти сборку на закреплённом
Gold-манифесте и локальной подложке Geofabrik. Сборщик ожидает новый каталог
`--out`. Если каталог релиза уже есть, используй готовый экспорт.

```bash
uv run -m pipelines.news_feed_aggregation.webapp.build_news_interactive \
  --city mexico_city \
  --batch-manifest data/news_feed_aggregation/maps/mexico_city/2026_mar_nov_combined_20261127T143208350187Z.manifest.json \
  --basemap data/news_feed_aggregation/maps/basemaps/geofabrik_vector_3f10a49aa5f96135_99476ec9da.json \
  --period-label 'Mar–Nov 2026' \
  --out data/news_feed_aggregation/maps/mexico_city/2026_mar_nov_combined_20261127T143208350187Z_iphone
```

Проверь на узком экране, что фильтр виден, лента и слои открываются снизу по
одному, а выбор записи ленты открывает карточку. Затем запусти тесты и опубликуй
конкретный экспорт.

```bash
uv run python -m unittest discover -s tests &&
uv run -m pipelines.news_feed_aggregation.webapp.deploy \
  --input 2026_mar_nov_combined_20261127T143208350187Z_iphone \
  --identity ~/.ssh/citycrimeradar_deploy \
  --known-hosts ~/.ssh/citycrimeradar_known_hosts
```

После публикации проверь HTML и изображение для предпросмотра ссылки по HTTPS.
Две версии favicon (16 и 32 px) встроены в HTML. Скрипт публикует
`link-preview.jpg` вместе с экспортом.

```bash
curl -fsS --range 0-8191 https://citycrimeradar.online/ |
  grep -Eo 'viewport-fit=cover|rel="icon"|https://citycrimeradar.online/link-preview.jpg'
curl -fsSI https://citycrimeradar.online/link-preview.jpg
```

При релизе прошли **365 тестов**. Публичный HTML совпал с локальным экспортом
после удаления внутренних путей. Проверены оба favicon и JPEG предпросмотра.
Компоновка проверена при ширине 390 px во встроенном браузере.

## Привязка поддомена n8n

На той же ВМ уже работали карта и n8n. Для `n8n.citycrimeradar.online` использовали существующий контейнер Caddy и тот же сервис `n8n:5678`.

### 1. Создать DNS-запись

В GoDaddy открой **Domain → DNS → DNS Records → Add New Record**. Создай A-запись с именем `n8n`, значением `35.212.232.34` и TTL **1/2 Hour**. После сохранения проверь ответ DNS с локального компьютера.

```bash
dig +short @ns43.domaincontrol.com n8n.citycrimeradar.online A
dig +short n8n.citycrimeradar.online A
```

Обе команды должны вернуть `35.212.232.34`. Авторитетный сервер GoDaddy может начать отдавать запись раньше локального резолвера.

### 2. Добавить маршрут Caddy

Перед изменением на ВМ прогнали полный набор тестов проекта из корня репозитория. Все 365 тестов прошли.

```bash
uv run python -m unittest discover -s tests
```

На ВМ под `al_dzhumurat` текущий пользователь уже имел доступ к Docker. Использовали временный файл для проверки конфигурации, затем перечитали её в запущенном контейнере.

```bash
(
  set -eu
  cd ~/n8n
  config=Caddyfile.citycrimeradar
  next=$(mktemp)
  trap 'rm -f "$next"' EXIT
  cat "$config" > "$next"

  if ! grep -Fxq 'n8n.citycrimeradar.online {' "$config"; then
    printf '\nn8n.citycrimeradar.online {\n    reverse_proxy n8n:5678\n}\n' >> "$next"
  fi

  docker compose exec -T caddy caddy validate --config - --adapter caddyfile < "$next"

  backup=$(mktemp "$config.backup.XXXXXXXX")
  cp "$config" "$backup"
  cat "$next" > "$config"

  if ! docker compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile; then
    cat "$backup" > "$config"
    exit 1
  fi
  printf 'Backup: %s\n' "$backup"
)
```

Caddyfile примонтирован в контейнер как отдельный файл. Запись через `cat … > "$config"` сохраняет привязку к этому файлу, и Caddy видит изменения при `reload`. При неудачной перезагрузке скрипт восстанавливает файл из резервной копии. При успешной перезагрузке Caddy автоматически выпускает сертификат для нового имени.

### 3. Проверить HTTPS и действующие маршруты

```bash
curl -fsS https://n8n.citycrimeradar.online/healthz
curl -fsS https://35.212.232.34.sslip.io/healthz
curl -fsSI https://citycrimeradar.online/
```

Оба адреса n8n вернули `{"status":"ok"}`, карта ответила `HTTP 200`. Затем открыли [страницу входа n8n](https://n8n.citycrimeradar.online/) в Chrome. URL вебхуков, настройки n8n и переменная `N8N_URL` в GitHub Actions остались на прежних значениях.
