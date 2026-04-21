import cv2
import numpy as np


def draw_hough_line(img, rho, theta, color, thickness=2):
    """Draw a line that extends across the entire image given rho and theta."""
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x0, y0 = cos_t * rho, sin_t * rho

    # just pick a large enough number so the line goes edge-to-edge
    length = 2000
    p1 = (int(x0 - length * sin_t), int(y0 + length * cos_t))
    p2 = (int(x0 + length * sin_t), int(y0 - length * cos_t))

    cv2.line(img, p1, p2, color, thickness)


def remove_duplicates(lines, min_gap=30):
    """
    Get rid of lines that are too close together.
    We sort by |rho| and only keep a line if it's far enough
    from the last one we kept.
    """
    if not lines:
        return []

    lines = sorted(lines, key=lambda l: abs(l[0]))
    kept = [lines[0]]

    for rho, theta in lines[1:]:
        prev_rho = kept[-1][0]
        if abs(abs(rho) - abs(prev_rho)) > min_gap:
            kept.append((rho, theta))

    return kept


def main():
    img = cv2.imread("chessboard.jpg")
    if img is None:
        print("Can't load image — double check the file path.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # small blur helps clean up noise before edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # run Hough transform — threshold might need tweaking depending on the image
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=150)

    if lines is None:
        print("No lines found. Maybe try a lower threshold?")
        return

    horizontal = []
    vertical = []

    for line in lines:
        rho, theta = line[0]
        angle = np.degrees(theta)

        # theta near 90° => horizontal, near 0° or 180° => vertical
        if abs(angle - 90) < 5:
            horizontal.append((rho, theta))
        elif angle < 5 or angle > 175:
            vertical.append((rho, theta))

    # clean up clustered detections
    horizontal = remove_duplicates(horizontal, min_gap=25)
    vertical = remove_duplicates(vertical, min_gap=25)

    output = img.copy()

    for rho, theta in horizontal:
        draw_hough_line(output, rho, theta, color=(0, 255, 0))  # green

    for rho, theta in vertical:
        draw_hough_line(output, rho, theta, color=(0, 0, 255))  # red

    print(f"Found {len(horizontal)} horizontal, {len(vertical)} vertical lines")

    cv2.imwrite("chessboard_hough_result.jpg", output)
    print("Saved to chessboard_hough_result.jpg")


if __name__ == "__main__":
    main()