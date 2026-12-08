import cv2
import numpy as np


def create_sample_passport(output_path: str = "sample_passport.png") -> None:
    """Generate a synthetic passport image with valid ICAO 9303 TD3 MRZ lines."""
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255

    line1 = "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    line2 = "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02"

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "PASSPORT / PASSEPORT", (50, 80), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "REPUBLIC OF INDIA", (50, 130), font, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "SURNAME: DEMO", (50, 200), font, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "GIVEN NAME: NAME", (50, 240), font, 0.7, (0, 0, 0), 2)

    cv2.putText(img, line1, (40, 480), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, line2, (40, 530), font, 0.75, (0, 0, 0), 2)

    cv2.imwrite(output_path, img)
    print(f"Generated {output_path}")


def create_sample_non_mrz(output_path: str = "sample_non_mrz.png") -> None:
    """Generate a synthetic non-MRZ identity card image for testing."""
    img = np.ones((500, 850, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, "NATIONAL IDENTITY CARD", (50, 70), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "ID NUMBER: ID98765432", (50, 150), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, "NAME: DEMO USER", (50, 210), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, "DOB: 01/01/1990", (50, 270), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, "EXPIRY: 01/01/2030", (50, 330), font, 0.75, (0, 0, 0), 2)

    cv2.imwrite(output_path, img)
    print(f"Generated {output_path}")


if __name__ == "__main__":
    create_sample_passport()
    create_sample_non_mrz()
