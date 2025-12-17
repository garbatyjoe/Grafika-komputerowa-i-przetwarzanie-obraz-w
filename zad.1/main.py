import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

def main():
    # Adres URL poprawionego obrazu (Lena z repo OpenCV)
    url = "https://github.com/opencv/opencv/raw/master/samples/data/lena.jpg"

    try:
        # Dodajemy nagłówek User-Agent, żeby uniknąć błędu 403
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req) as resp:
            image_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            print("Nie udało się zdekodować obrazu. Sprawdź URL.")
            return

    except Exception as e:
        print(f"Błąd podczas wczytywania obrazu: {e}")
        return

    # Konwersja do RGB (dla matplotlib)
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 5))

    # Oryginalny obraz
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Obraz Oryginalny (RGB)')
    plt.axis('off')

    # Konwersja do skali szarości
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Zmniejszenie o 50%
    height, width = img_gray.shape
    new_dim = (width // 2, height // 2)
    img_resized = cv2.resize(img_gray, new_dim, interpolation=cv2.INTER_AREA)

    # Obrót o 90 stopni zgodnie z ruchem wskazówek zegara
    img_final = cv2.rotate(img_resized, cv2.ROTATE_90_CLOCKWISE)

    # Obraz po przetworzeniu
    plt.subplot(1, 2, 2)
    plt.imshow(img_final, cmap='gray')
    plt.title('Obraz Wynikowy (po obróbce)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # Wyświetlenie macierzy
    print("\n--- Macierz obrazu wynikowego (tablica liczb) ---")
    print(f"Typ danych: {img_final.dtype}")
    print(f"Wymiary macierzy: {img_final.shape}")
    print(img_final)

if __name__ == "__main__":
    main()
