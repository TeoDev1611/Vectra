# VECTRA: Virtual Engineering Control & Tracking Assistant

VECTRA es un sistema de control de interfaz de usuario basado en visión artificial que utiliza principios de **Álgebra Lineal** para mapear movimientos de la mano en un espacio tridimensional ($R^3$) a coordenadas de pantalla en un espacio bidimensional ($R^2$).

Este proyecto fue desarrollado para demostrar la intersección entre las matemáticas abstractas, la ingeniería mecánica y el potencial de emprendimiento tecnológico.

## 🚀 Características
- **Control sin contacto:** Manejo del mouse mediante gestos.
- **Base Matemática:** Implementa transformaciones lineales, normas euclidianas y combinaciones convexas para el suavizado de movimiento.
- **Optimizado:** Incluye versiones para máxima compatibilidad (`pynput`) y versiones enfocadas en la demostración algebraica.

## 🛠️ Instalación
Asegúrate de tener un entorno de Python 3.10+ y ejecuta:
```bash
pip install opencv-python mediapipe numpy pynput screeninfo
```

## 📂 Archivos Principales
- `vectra_ultra_v5.py`: Versión orientada a la demostración de fórmulas algebraicas.
- `vectra_pynput.py`: Versión de alto rendimiento optimizada para sistemas Linux.

## 🎓 Contexto Académico
Este proyecto analiza cómo las transformaciones lineales y el cálculo vectorial permiten resolver problemas de ergonomía y eficiencia en la ingeniería, presentando una solución de software que reemplaza hardware costoso, lo que constituye una oportunidad de emprendimiento en el sector industrial.
