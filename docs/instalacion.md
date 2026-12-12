# Instalación

Dos equipos: Fedora nativo con la RTX 4070 (el de la propuesta) y Ubuntu en WSL2 con la GTX 1650 Ti.
Los comandos de Fedora siguen las guías de RPM Fusion consultadas el 2026-12-11; si cambian, la guía
manda. La sección A es también el punto 2 de la propuesta: cómo se instala el driver.

## A. Fedora con GPU NVIDIA y Secure Boot

### A1. Firma de módulos para Secure Boot (antes de instalar el driver)

Con Secure Boot activo, el kernel solo carga módulos firmados con una clave en la que confía el
firmware. `akmods` compila el módulo de NVIDIA en el equipo y lo firma con una clave propia, que hay
que registrar una vez como MOK (*Machine Owner Key*). Fuente: [RPM Fusion · Secure Boot](https://rpmfusion.org/Howto/Secure%20Boot).

```bash
mokutil --sb-state
```

```bash
sudo dnf install kmodtool akmods mokutil openssl
```

```bash
sudo kmodgenca -a
```

```bash
sudo mokutil --import /etc/pki/akmods/certs/public_key.der
```

```bash
systemctl reboot
```

Al reiniciar aparece *MOK Management*: **Enroll MOK → Continue → Yes**, escribir la contraseña
definida con `mokutil --import` (teclado QWERTY) y reiniciar.

### A2. Driver de NVIDIA (módulo abierto)

Habilitar los repositorios de RPM Fusion según su [página de configuración](https://rpmfusion.org/Configuration), y luego
([RPM Fusion · NVIDIA](https://rpmfusion.org/Howto/NVIDIA)):

```bash
sudo dnf update -y
```

```bash
sudo dnf install akmod-nvidia xorg-x11-drv-nvidia-cuda
```

Esperar unos 5 minutos a que `akmods` compile y firme el módulo. Según RPM Fusion, `akmod-nvidia`
usa por defecto la variante abierta del módulo. Verificar:

```bash
modinfo -F version nvidia
```

```bash
modinfo -F license nvidia
```

```bash
modinfo nvidia | grep -E '^signer'
```

Reiniciar y comprobar `nvidia-smi`. **No actualizar el kernel ni el driver la semana de la sustentación.**

### A3. Herramientas de medición

`strace` para el punto 2 y `perf` para contar los ciclos de la CPU en el punto 4:

```bash
sudo dnf install strace perf python3-pip
```

### A4. Ollama como servicio

Instalador oficial ([docs.ollama.com/linux](https://docs.ollama.com/linux)). Crea el usuario `ollama`
y el servicio `systemd`; los modelos quedan en `/usr/share/ollama/.ollama/models`.

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

## B. WSL2 (Windows con GPU NVIDIA)

En WSL2 **no se instala driver de NVIDIA dentro de Linux**: el driver de Windows se expone en WSL como
`libcuda.so` ([NVIDIA · CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)) y la GPU
llega por `/dev/dxg`; en el equipo del proyecto la biblioteca está en `/usr/lib/wsl/lib`. Basta con un
driver reciente en Windows; `nvidia-smi` funciona dentro de WSL.

Para la traza del punto 2:

```bash
sudo apt install strace
```

Ollama sin permisos de administrador (lo que se hizo en el equipo con WSL2). Se usa el servidor con su
configuración por defecto: variables como `OLLAMA_NUM_PARALLEL` cambian cuántas capas caben en la GPU y, con
eso, los tokens/s del punto 5.

```bash
mkdir -p ~/.local/opt/ollama && cd ~/.local/opt/ollama
```

```bash
curl -fL -o ollama.tar.zst https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst
```

Descomprimir (requiere `zstd`: `sudo apt install zstd`) y arrancar el servidor:

```bash
tar --use-compress-program=unzstd -xf ollama.tar.zst
```

```bash
~/.local/opt/ollama/bin/ollama serve
```

## C. Entorno de Python del proyecto (ambos equipos)

```bash
bash scripts/setup.sh
```

Con soporte de nube para el punto 7:

```bash
bash scripts/setup.sh --nube
```

Credenciales para el punto 7 (opcionales). Claude: `ant auth login` (o la variable `ANTHROPIC_API_KEY`).
Gemini: variable `GEMINI_API_KEY` creada en Google AI Studio. Las claves pueden ir en un archivo
`.env` en la raíz: `cp .env.example .env && chmod 600 .env` y completarlo en un editor; el script lo
lee y `.gitignore` lo excluye del repositorio. La API de Claude no tiene nivel
gratuito; Gemini sí ([precios de Claude](https://platform.claude.com/docs/en/about-claude/pricing),
[precios de Gemini](https://aistudio.google.com/docs/pricing)).
