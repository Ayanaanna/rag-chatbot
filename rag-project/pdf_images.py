
import pymupdf as fitz
import os
import re


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

PDF_PATH = "documents/sample.pdf"
OUTPUT_FOLDER = "visuals"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# --------------------------------------------------
# CAPTION DETECTION
# --------------------------------------------------

CAPTION_PATTERN = re.compile(
    r"^\s*(Figure|Fig\.?|Table|Chart|Graph|Diagram|Exhibit|Scheme)\s*"
    r"[\dA-Za-z\-\.]*\s*[:\.\-]?\s*",
    re.IGNORECASE
)


def is_caption(text):
    return bool(CAPTION_PATTERN.match(text.strip()))


# --------------------------------------------------
# RECTANGLE HELPERS
# --------------------------------------------------

def expand_rect(rect, margin=8):
    return fitz.Rect(
        rect.x0 - margin,
        rect.y0 - margin,
        rect.x1 + margin,
        rect.y1 + margin
    )


def rect_area(rect):
    return max(0, rect.width) * max(0, rect.height)


def rect_distance(a, b):

    dx = max(b.x0 - a.x1, a.x0 - b.x1, 0)
    dy = max(b.y0 - a.y1, a.y0 - b.y1, 0)

    return (dx ** 2 + dy ** 2) ** 0.5


def merge_rectangles(rects):

    if not rects:
        return None

    result = fitz.Rect(rects[0])

    for rect in rects[1:]:
        result |= fitz.Rect(rect)

    return result


# --------------------------------------------------
# GET TEXT BLOCKS
# --------------------------------------------------

def get_text_blocks(page):

    blocks = []

    page_dict = page.get_text("dict")

    for block in page_dict["blocks"]:

        if block["type"] != 0:
            continue

        lines = []

        for line in block.get("lines", []):

            for span in line.get("spans", []):

                text = span.get("text", "").strip()

                if text:
                    lines.append(text)

        text = " ".join(lines).strip()

        if not text:
            continue

        bbox = fitz.Rect(block["bbox"])

        blocks.append({
            "text": text,
            "bbox": bbox,
            "is_caption": is_caption(text)
        })

    return blocks


# --------------------------------------------------
# EXTRACT EMBEDDED IMAGES
# --------------------------------------------------

def extract_embedded_images(page, page_number, document_id):

    results = []

    images = page.get_images(full=True)

    for image_index, image in enumerate(images):

        xref = image[0]

        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []

        if not rects:
            continue

        for rect_index, rect in enumerate(rects):

            try:
                pix = fitz.Pixmap(page.parent, xref)

                if pix.alpha:
                    pix = fitz.Pixmap(
                        fitz.csRGB,
                        pix
                    )

                filename = (
                    f"{document_id}_"
                    f"page_{page_number}_"
                    f"image_{image_index + 1}_"
                    f"{rect_index + 1}.png"
                )

                path = os.path.join(
                    OUTPUT_FOLDER,
                    filename
                )

                pix.save(path)

                pix = None

                print(
                    f"Embedded image found: {path}"
                )

                results.append({
                    "type": "image",
                    "page": page_number,
                    "bbox": rect,
                    "path": path
                })

            except Exception as e:

                print(
                    f"Could not extract image: {e}"
                )

    return results


# --------------------------------------------------
# FIND TABLES
# --------------------------------------------------

def extract_tables(page, page_number, document_id):

    results = []

    try:
        tables = page.find_tables()

    except Exception as e:

        print(
            f"Table detection unavailable on page "
            f"{page_number}: {e}"
        )

        return results

    for table_index, table in enumerate(tables.tables):

        bbox = fitz.Rect(table.bbox)

        # Ignore extremely small detections
        if rect_area(bbox) < 1000:
            continue

        filename = (
            f"{document_id}_"
            f"page_{page_number}_"
            f"table_{table_index + 1}.png"
        )

        path = os.path.join(
            OUTPUT_FOLDER,
            filename
        )

        # Add small margin
        crop_rect = expand_rect(bbox, 8)

        crop_rect &= page.rect

        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2),
            clip=crop_rect
        )

        pix.save(path)

        print(
            f"Table found: {path}"
        )

        results.append({
            "type": "table",
            "page": page_number,
            "bbox": bbox,
            "path": path
        })

    return results


# --------------------------------------------------
# VECTOR FIGURE DETECTION
# --------------------------------------------------

def extract_vector_figures(
    page,
    page_number,
    document_id,
    text_blocks,
    existing_tables
):

    drawings = page.get_drawings()

    if not drawings:
        return []

    # --------------------------------------------------
    # Create drawing rectangles
    # --------------------------------------------------

    drawing_rects = []

    for drawing in drawings:

        rect = drawing.get("rect")

        if rect is None:
            continue

        # Ignore tiny decorative objects
        if rect_area(rect) < 20:
            continue

        drawing_rects.append(
            fitz.Rect(rect)
        )

    if not drawing_rects:
        return []

    # --------------------------------------------------
    # Create candidate visual regions
    #
    # Instead of aggressively merging everything,
    # start from large drawing objects and attach nearby
    # drawing objects.
    # --------------------------------------------------

    candidates = []

    for base_rect in drawing_rects:

        # We only want meaningful drawing regions
        if rect_area(base_rect) < 200:
            continue

        group = [base_rect]

        for other in drawing_rects:

            if other == base_rect:
                continue

            distance = rect_distance(
                base_rect,
                other
            )

            # Nearby vector elements probably belong
            # to the same figure.
            if distance <= 15:

                group.append(other)

        merged = merge_rectangles(group)

        if merged is None:
            continue

        # Only keep reasonably sized visual regions
        if rect_area(merged) < 1500:
            continue

        candidates.append(merged)

    # --------------------------------------------------
    # Merge only strongly overlapping candidates
    # --------------------------------------------------

    final_regions = []

    for candidate in candidates:

        merged = False

        for i, existing in enumerate(final_regions):

            intersection = candidate & existing

            if not intersection.is_empty:

                intersection_area = rect_area(
                    intersection
                )

                smaller_area = min(
                    rect_area(candidate),
                    rect_area(existing)
                )

                overlap = (
                    intersection_area /
                    smaller_area
                )

                if overlap > 0.5:

                    final_regions[i] = (
                        candidate | existing
                    )

                    merged = True
                    break

        if not merged:

            final_regions.append(candidate)

    # --------------------------------------------------
    # Remove regions that are actually tables
    # --------------------------------------------------

    clean_regions = []

    for region in final_regions:

        inside_table = False

        for table in existing_tables:

            table_rect = table["bbox"]

            intersection = region & table_rect

            if not intersection.is_empty:

                overlap = (
                    rect_area(intersection) /
                    min(
                        rect_area(region),
                        rect_area(table_rect)
                    )
                )

                if overlap > 0.5:

                    inside_table = True
                    break

        if not inside_table:

            clean_regions.append(region)

    # --------------------------------------------------
    # Find captions
    # --------------------------------------------------

    captions = [
        block
        for block in text_blocks
        if block["is_caption"]
    ]

    results = []

    used_regions = set()

    for caption in captions:

        caption_rect = caption["bbox"]

        caption_text = caption["text"]

        # Table captions should normally be handled
        # by table detection.
        if re.match(
            r"^\s*Table",
            caption_text,
            re.IGNORECASE
        ):
            continue

        best_region = None
        best_score = float("inf")
        best_index = None

        for index, region in enumerate(
            clean_regions
        ):

            if index in used_regions:
                continue

            distance = rect_distance(
                caption_rect,
                region
            )

            area = rect_area(region)

            # Prefer nearby regions, but also prefer
            # sufficiently large regions.
            score = distance - min(
                area / 10000,
                30
            )

            if score < best_score:

                best_score = score
                best_region = region
                best_index = index

        if best_region is None:
            continue

        # --------------------------------------------------
        # Check that candidate is reasonably close
        # --------------------------------------------------

        distance = rect_distance(
            caption_rect,
            best_region
        )

        if distance > 180:
            continue

        used_regions.add(best_index)

        # --------------------------------------------------
        # Add nearby text labels
        # --------------------------------------------------

        figure_rect = fitz.Rect(
            best_region
        )

        for block in text_blocks:

            if block["is_caption"]:
                continue

            block_rect = block["bbox"]

            distance_to_figure = rect_distance(
                figure_rect,
                block_rect
            )

            if distance_to_figure <= 30:

                figure_rect |= block_rect

        # Include caption itself
        figure_rect |= caption_rect

        # Add small margin
        figure_rect = expand_rect(
            figure_rect,
            10
        )

        figure_rect &= page.rect

        # --------------------------------------------------
        # Save figure
        # --------------------------------------------------

        figure_number_match = re.search(
            r"(Figure|Fig\.?)\s*"
            r"([\dA-Za-z\-\.]+)",
            caption_text,
            re.IGNORECASE
        )

        if figure_number_match:

            figure_number = (
                figure_number_match.group(2)
            )

        else:

            figure_number = str(
                len(results) + 1
            )

        filename = (
            f"{document_id}_"
            f"page_{page_number}_"
            f"figure_{figure_number}.png"
        )

        path = os.path.join(
            OUTPUT_FOLDER,
            filename
        )

        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2),
            clip=figure_rect
        )

        pix.save(path)

        print(
            f"Vector figure found: {path}"
        )

        results.append({
            "type": "figure",
            "page": page_number,
            "bbox": figure_rect,
            "caption": caption_text,
            "path": path
        })

    return results


# --------------------------------------------------
# MAIN PROCESS
# --------------------------------------------------

def process_pdf(pdf_path):

    document_id = os.path.splitext(
        os.path.basename(pdf_path)
    )[0]

    doc = fitz.open(pdf_path)

    all_visuals = []

    print("\n================================")
    print("VISUAL EXTRACTION STARTED")
    print("================================")

    for page_number, page in enumerate(
        doc,
        start=1
    ):

        print(
            f"\n========== PAGE {page_number} =========="
        )

        text_blocks = get_text_blocks(page)

        # ----------------------------------------------
        # 1. Embedded images
        # ----------------------------------------------

        images = extract_embedded_images(
            page,
            page_number,
            document_id
        )

        all_visuals.extend(images)

        # ----------------------------------------------
        # 2. Tables
        # ----------------------------------------------

        tables = extract_tables(
            page,
            page_number,
            document_id
        )

        all_visuals.extend(tables)

        # ----------------------------------------------
        # 3. Vector figures
        # ----------------------------------------------

        figures = extract_vector_figures(
            page,
            page_number,
            document_id,
            text_blocks,
            tables
        )

        all_visuals.extend(figures)

    doc.close()

    print("\n================================")
    print("VISUAL EXTRACTION COMPLETE")
    print("================================")

    print(
        f"Total visuals found: {len(all_visuals)}"
    )

    for visual in all_visuals:

        print(
            f"{visual['type']} | "
            f"page {visual['page']} | "
            f"{visual['path']}"
        )

    return all_visuals


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":

    process_pdf(PDF_PATH)
