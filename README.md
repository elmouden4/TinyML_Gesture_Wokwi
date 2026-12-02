# TinyML — Reconnaissance de Gestes en Temps Réel sur ESP32 (Wokwi + MQTT + phyphox)

**Auteur :** Ali EL MOUDEN  
**Numéro d'Apogée :** `25034860`  
**Formation :** Master IAE — Semestre 3 (Université Ibn Zohr, Faculté des Sciences Appliquées d'Aït Melloul)

---

## Présentation du projet

Ce dépôt contient l'implémentation complète du **TP 2 de TinyML** visant à déployer un modèle de classification de gestes **CNN quantifié en INT8** (TensorFlow Lite for Microcontrollers) sur un microcontrôleur **ESP32** simulé sous **Wokwi**.

Le pipeline fonctionne de bout en bout en temps réel :
1. **Acquisition capteur :** L'application smartphone **phyphox** diffuse les données d'accéléromètre $(x, y, z, t)$ au format JSON via Wi-Fi.
2. **Transport MQTT :** Un broker local **Eclipse Mosquitto** reçoit les trames sur le port `1883` et le topic `tinyml/tp2/25034860/acc`.
3. **Validation PC :** Un script Python (`test_mqtt.py`) vérifie le flux en temps réel, trace les courbes d'accélération et archive les données brutes au format CSV.
4. **Inférence embarquée (ESP32 / Wokwi) :** L'ESP32 virtuel se connecte au broker via `host.wokwi.internal`, exécute le modèle `gesture_model_int8_25034860.tflite` et allume la LED correspondant à la classe prédite.

---

## Architecture matérielle et correspondance des classes

Le circuit simulé (`diagram.json`) relie l'ESP32 DevKit v1 à 4 LEDs via des résistances de limitation de courant de $220\ \Omega$ :

| Classe | Geste | Broche ESP32 | Couleur LED |
| :--- | :--- | :--- | :--- |
| **0** | Repos (*Idle*) | `GPIO 23` (`D23`) | Rouge (`led0`) |
| **1** | Cercle (*Circle*) | `GPIO 21` (`D21`) | Verte (`led1`) |
| **2** | Ligne (*Line*) | `GPIO 19` (`D19`) | Bleue (`led2`) |
| **3** | Zigzag (*Zigzag*) | `GPIO 18` (`D18`) | Jaune (`led3`) |

---

## Structure du dépôt

```text
TinyML_Gesture_Wokwi/
├── diagram.json                         # Schéma électronique Wokwi (ESP32 + 4 LEDs)
├── platformio.ini                       # Configuration PlatformIO et dépendances (TFLM, PubSubClient, ArduinoJson)
├── gesture_model_int8_25034860.tflite   # Modèle CNN quantifié en INT8 issu du TP 1
├── include/
│   └── model_data_25034860.h            # Tableau C aligné en mémoire (alignas(16)) du modèle INT8
├── src/
│   └── main.cpp                         # Firmware principal d'inférence TinyML + MQTT + pilotage LEDs
├── tp2_files/
│   ├── mosquitto.conf                   # Configuration du broker Mosquitto local (port 1883)
│   ├── mqtt_accelerometer.phyphox       # Configuration de l'expérience phyphox
│   ├── test_mqtt.py                     # Script Python de visualisation et d'enregistrement CSV
│   ├── leds_test.cpp                    # Firmware de validation unitaire des 4 LEDs
│   └── mqtt_test.cpp                    # Firmware de validation unitaire de la réception MQTT sur ESP32
├── results/                             # Journaux CSV des acquisitions capteurs
├── figures/                             # Captures d'écran de validation
└── README.md
```

---

## Installation et exécution pas à pas

### 1. Démarrer le broker MQTT Mosquitto
Depuis le dossier `tp2_files/`, lancer Mosquitto en mode verbeux sur le port `1883` :
```powershell
& "C:\Program Files\Mosquitto\mosquitto.exe" -c mosquitto.conf -v
```

### 2. Configurer et lancer phyphox sur smartphone
1. Importer le fichier `tp2_files/mqtt_accelerometer.phyphox` (configuré avec l'adresse IP locale du PC sur le port `1883` et le topic `tinyml/tp2/25034860/acc`).
2. Démarrer l'acquisition (**Play**).

### 3. Tester le flux MQTT côté PC (optionnel)
Activer l'environnement virtuel Python et lancer `test_mqtt.py` :
```powershell
& "C:\Users\tigmi\TinyML_TP\.venv\Scripts\Activate.ps1"
python tp2_files\test_mqtt.py
```

### 4. Générer le header C du modèle INT8
Convertir le modèle `.tflite` en tableau d'octets C aligné sur 16 octets :
```powershell
python -c "data = open('gesture_model_int8_25034860.tflite', 'rb').read(); lines = [', '.join(f'0x{b:02x}' for b in data[i:i+12]) for i in range(0, len(data), 12)]; body = ',\n  '.join(lines); open('include/model_data_25034860.h', 'w', encoding='utf-8').write(f'alignas(16) const unsigned char gesture_model_int8_25034860_tflite[] = {{\n  {body}\n}};\nconst unsigned int gesture_model_int8_25034860_tflite_len = {len(data)};\n')"
```

### 5. Compiler et exécuter la simulation Wokwi
1. Ouvrir le projet sous **VS Code** avec **PlatformIO** et **Wokwi Simulator**.
2. Compiler le firmware (`PlatformIO: Build`).
3. Ouvrir `diagram.json` et lancer la simulation Wokwi.

---

## Résultats et validation expérimentale

### 1. Environnement VS Code & Initialisation de l'espace de travail
Configuration de l'environnement de développement sous VS Code avec découverte des projets PlatformIO (`TinyML_Gesture_Wokwi` et `tp2_files`).

![Environnement VS Code](figures/vscode_env.png)

### 2. Broker Mosquitto et flux capteur Python (`test_mqtt.py`)
Le broker Mosquitto écoute sur le port `1883` et reçoit les paquets JSON publiés par `phyphox`. Le script Python trace en direct les accélérations sur les trois axes $(x, y, z)$.

![Démarrage Mosquitto](figures/mosquitto_start.png)
![Courbes accéléromètre en direct](figures/xyz_live.png)

### 3. Câblage Wokwi et démarrage de l'ESP32
Validation du schéma électronique dans Wokwi (ESP32 DevKit v1 + 4 LEDs et résistances $220\ \Omega$) et vérification du démarrage du bootloader (`rst:0x1 POWERON_RESET`, `entry 0x400805dc`).

![Bootloader ESP32 Wokwi](figures/wokwi_boot.png)
![Simulation Wokwi initiale](figures/wokwi_init.png)

### 4. Réception MQTT sur ESP32 (`mqtt_test.cpp`)
L'ESP32 virtuel se connecte au réseau `Wokwi-GUEST`, atteint le broker hôte via `host.wokwi.internal:1883` et reçoit les échantillons JSON sur le topic `tinyml/tp2/25034860/acc`.

![Réception MQTT sur Wokwi](figures/wokwi_mqtt_rx.png)

### 5. Inférence TinyML en temps réel et pilotage des LEDs (`main.cpp`)
Le modèle INT8 s'exécute sur l'ESP32 avec une latence d'inférence moyenne comprise entre **366 ms et 391 ms** (`invoke_us`), sans saturation d'entrée (`saturation: 0`). Chaque prédiction validée (`decision` $\neq -1$) active la LED correspondante :

* **Classe 0 (Repos) — LED Rouge (`D23`) :** score de confiance $\approx 0.996$
  ![Prédiction Classe 0 - LED Rouge](figures/pred_class0_red.png)

* **Classe 1 (Cercle) — LED Verte (`D21`) :** score de confiance $\approx 0.867 - 0.961$
  ![Prédiction Classe 1 - LED Verte](figures/pred_class1_green.png)
  ![LED Verte allumée](figures/led1_green.png)

* **Classe 3 (Zigzag) — LED Jaune (`D18`) :** activée lors des mouvements oscillatoires rapides
  ![LED Jaune allumée](figures/led3_yellow.png)

---

## Analyse rapide

* **Stabilité de décision :** Le mécanisme de rejet (`decision: -1` lorsque la confiance est insuffisante, par exemple avec des scores équilibrés `[0.33, 0.33, 0.33]`) évite les faux déclenchements de LEDs lors des transitions entre deux gestes.
* **Performances embarquées :** L'exécution sur ESP32 simulé dans Wokwi tourne autour de $60\%$ à $99\%$ de vitesse temps réel, ce qui explique une durée `invoke_us` d'environ $370\,000\ \mu\text{s}$ en simulation (nettement plus rapide sur matériel ESP32 physique).