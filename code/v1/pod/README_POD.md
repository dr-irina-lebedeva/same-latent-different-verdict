# Запуск на RunPod

1. Откройте https://huggingface.co/black-forest-labs/FLUX.1-schnell и нажмите Agree (если ещё не нажимали). Там же в Settings, Access Tokens создайте токен Read.
2. RunPod: RTX A6000 или A40 (48 ГБ), шаблон PyTorch 2.8, диск контейнера 120 ГБ, без volume.
3. В JupyterLab перетащите файл `latentlock_pod.tgz`, откройте Terminal в той же папке и вставьте:

       tar xzf latentlock_pod.tgz && bash latentlock_pod/run_all.sh

   Вставьте токен, когда попросит (он не показывается). Дальше вкладку можно закрыть.
4. Когда появится `latentlock_pod/results_v1_pod.tgz` и в конце `run.log` будет ALL DONE, скачайте этот файл и только потом удалите под.

Если что-то оборвалось, повторите ту же команду: готовое не пересчитывается. Прогресс: `tail -f latentlock_pod/run.log`.
