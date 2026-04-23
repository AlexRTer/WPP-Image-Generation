@echo off

set DOCKER_IMAGE=torch-compile-env

set ENV_ROOT=%cd%
set ENV_ROOT_CONTAINER=/workspace

docker run -it --rm --hostname torch-env --gpus all --ipc=host ^
    -w %ENV_ROOT_CONTAINER% -v "%ENV_ROOT%:%ENV_ROOT_CONTAINER%" ^
    -e USER=%USERNAME% "%DOCKER_IMAGE%"
