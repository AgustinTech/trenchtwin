"""Delimited text clouds (.xyz, .txt, .csv) and Leica .pts files."""

from __future__ import annotations

import codecs
import itertools

import numpy as np
import pytest

from trenchtwin.io import CloudFormatError, read_cloud, read_labels, write_cloud
from trenchtwin.model import PointCloud

XYZ = np.array([[1.5, 2.25, 3.0], [4.0, 5.5, 6.75]])


class TestDialects:
    @pytest.mark.parametrize(
        "content",
        [
            "1.5 2.25 3\n4 5.5 6.75\n",
            "1.5\t2.25\t3\n4\t5.5\t6.75\n",
            "1.5  \t 2.25 3\n  4 5.5    6.75  \n",
            "1.5,2.25,3\n4,5.5,6.75\n",
            "1.5, 2.25, 3\n4, 5.5, 6.75\n",
            "1.5;2.25;3\n4;5.5;6.75\n",
            "1.5 ; 2.25 ; 3\n4 ; 5.5 ; 6.75\n",
            "1.5;2.25;3;\n4;5.5;6.75;\n",
            "1.5,2.25,3,\n4,5.5,6.75,\n",
            "1.5 2.25 3\r\n4 5.5 6.75\r\n",
            "1.5 2.25 3\n4 5.5 6.75",
            '"1.5","2.25","3"\n"4","5.5","6.75"\n',
            "+1.5 2.25e0 3.\n4.0E+00 .55e1 6.75\n",
        ],
        ids=[
            "spaces",
            "tabs",
            "mixed-whitespace",
            "comma",
            "comma-space",
            "semicolon",
            "semicolon-spaced",
            "trailing-semicolon",
            "trailing-comma",
            "crlf",
            "no-final-newline",
            "quoted",
            "number-syntax",
        ],
    )
    def test_delimiters(self, write_file, content) -> None:
        np.testing.assert_array_equal(read_cloud(write_file("a.xyz", content)).world, XYZ)

    @pytest.mark.parametrize(
        "content",
        [
            "1,5;2,25;3\n4;5,5;6,75\n",
            "1,5\t2,25\t3\n4\t5,5\t6,75\n",
            "1,5 2,25 3\n4 5,5 6,75\n",
            "x;y;z\n1,5;2,25;3\n4;5,5;6,75\n",
        ],
        ids=["semicolon", "tab", "space", "semicolon-header"],
    )
    def test_decimal_comma(self, write_file, content) -> None:
        np.testing.assert_array_equal(read_cloud(write_file("a.csv", content)).world, XYZ)

    def test_european_export_at_utm_scale(self, write_file) -> None:
        content = "X;Y;Z;Intensidad\n440012,3456;4474003,1234;651,789;1200\n"
        cloud = read_cloud(write_file("export.csv", content))
        np.testing.assert_array_equal(cloud.world, [[440012.3456, 4474003.1234, 651.789]])
        np.testing.assert_array_equal(cloud.offset, [440012.0, 4474003.0, 0.0])

    @pytest.mark.parametrize("suffix", [".xyz", ".txt", ".csv"])
    def test_suffixes(self, write_file, suffix) -> None:
        np.testing.assert_array_equal(
            read_cloud(write_file(f"a{suffix}", "1.5 2.25 3\n4 5.5 6.75\n")).world, XYZ
        )


class TestComments:
    def test_comments_blank_lines_and_inline_comments(self, write_file) -> None:
        content = (
            "# exported by a scanner\n\n// second comment\n   \n"
            "1.5 2.25 3   # first point\n\n# in between\n4 5.5 6.75\n\n"
        )
        np.testing.assert_array_equal(read_cloud(write_file("a.xyz", content)).world, XYZ)

    def test_double_slash_comments_inside_the_data(self, write_file) -> None:
        content = "1.5 2.25 3\n// block 2\n4 5.5 6.75\n"
        np.testing.assert_array_equal(read_cloud(write_file("a.txt", content)).world, XYZ)

    def test_leading_point_count_is_skipped(self, write_file) -> None:
        np.testing.assert_array_equal(
            read_cloud(write_file("a.xyz", "2\n1.5 2.25 3\n4 5.5 6.75\n")).world, XYZ
        )

    @pytest.mark.parametrize(
        "comment",
        [
            "# crs EPSG:25830",
            "# CRS: 25830",
            "// crs=epsg::25830",
            "#crs urn:ogc:def:crs:EPSG::25830",
        ],
    )
    def test_crs_comment(self, write_file, comment) -> None:
        cloud = read_cloud(write_file("a.xyz", f"{comment}\n# x y z\n1 2 3\n"))
        assert cloud.crs == "EPSG:25830"

    def test_comment_mentioning_crs_words_is_not_a_crs(self, write_file) -> None:
        assert read_cloud(write_file("a.xyz", "# crs_x crs_y crs_z\n1 2 3\n")).crs is None


class TestHeaders:
    @pytest.mark.parametrize(
        "header",
        [
            "x y z",
            "X,Y,Z",
            "Easting;Northing;Elevation",
            "easting (m), northing (m), elevation (m)",
            "X [m]\tY [m]\tZ [m]",
            '"x","y","z"',
        ],
    )
    def test_coordinate_names(self, write_file, header) -> None:
        delimiter = (
            ";" if ";" in header else "\t" if "\t" in header else "," if "," in header else " "
        )
        rows = "\n".join(delimiter.join(f"{v:g}" for v in row) for row in XYZ)
        np.testing.assert_array_equal(
            read_cloud(write_file("a.csv", f"{header}\n{rows}\n")).world, XYZ
        )

    def test_comma_separated_names_over_space_separated_data(self, write_file) -> None:
        cloud = read_cloud(write_file("a.txt", "x, y, z\n1.5 2.25 3\n4 5.5 6.75\n"))
        np.testing.assert_array_equal(cloud.world, XYZ)

    def test_columns_in_any_order_with_unknown_columns(self, write_file) -> None:
        content = (
            "Nx,Classification,Z,Blue,X,Green,Intensity,Y,Red\n"
            "0.1,2,3,30,1.5,20,700,2.25,10\n"
            "0.2,4,6.75,60,4,50,900,5.5,40\n"
        )
        path = write_file("a.csv", content)
        cloud = read_cloud(path)
        np.testing.assert_array_equal(cloud.world, XYZ)
        np.testing.assert_array_equal(cloud.intensity, [700, 900])
        np.testing.assert_array_equal(cloud.rgb, [[10, 20, 30], [40, 50, 60]])
        np.testing.assert_array_equal(read_labels(path), [2, 4])

    @pytest.mark.parametrize(
        "header",
        [
            "//X,Y,Z,R,G,B,Intensity",  # CloudCompare
            "# x y z r g b intensity",
            "x,y,z,red,green,blue,scalar_Intensity",
            "X,Y,Z,Rf,Gf,Bf,I",
        ],
    )
    def test_colour_and_intensity_names(self, write_file, header) -> None:
        colours = "0.0392,0.0784,0.1176" if "Rf" in header else "10,20,30"
        cloud = read_cloud(write_file("a.txt", f"{header}\n1,2,3,{colours},55\n"))
        np.testing.assert_array_equal(cloud.rgb, [[10, 20, 30]])
        np.testing.assert_array_equal(cloud.intensity, [55])

    def test_commented_header_needs_matching_column_count(self, write_file) -> None:
        # "# x y z" does not describe 4 columns: fall back to x y z intensity.
        cloud = read_cloud(write_file("a.xyz", "# x y z\n1 2 3 9\n"))
        np.testing.assert_array_equal(cloud.intensity, [9])
        # An unrelated comment is not mistaken for a header.
        cloud = read_cloud(write_file("b.xyz", "# scanned with care\n1 2 3 9\n"))
        np.testing.assert_array_equal(cloud.intensity, [9])

    def test_comment_with_duplicate_names_is_not_a_header(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "# x x z\n1 2 3\n"))
        np.testing.assert_array_equal(cloud.world, [[1, 2, 3]])

    def test_quotes_first_seen_after_the_sampled_lines(self, write_file) -> None:
        content = "1,2,3\n" * 25 + '"4","5","6"\n'
        np.testing.assert_array_equal(read_cloud(write_file("a.csv", content)).world[-1], [4, 5, 6])

    def test_incomplete_colour_triple_is_ignored(self, write_file) -> None:
        cloud = read_cloud(write_file("a.csv", "x,y,z,r,g\n1,2,3,4,5\n"))
        assert cloud.rgb is None

    def test_header_after_point_count(self, write_file) -> None:
        cloud = read_cloud(write_file("a.txt", "1\nx y z\n1 2 3\n"))
        np.testing.assert_array_equal(cloud.world, [[1, 2, 3]])

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("x y\n1 2\n", r"Line 2: found 2 value\(s\), but each point needs at least 3"),
            ("x,y,h\n1,2,3\n", r"header row \(line 1\) has no z column"),
            ("east,elev,foo\n1,2,3\n", r"has no y column"),
            ("x,x,y,z\n1,2,3,4\n", r"Columns 1 and 2 are both named as x"),
            ("x y z intensity\n1 2 3\n", r"names 4 columns, but line 2 has only 3 values"),
            ("hello world foo\n1 2 3\n", r"Line 1 is neither numeric data nor a header row"),
            ("x y z\n", r"^The file has a header row but no points\.$"),
            ("# only\n// comments\n\n", r"^The file contains no points\.$"),
            ("\n\n   \n", r"^The file contains no points\.$"),
        ],
    )
    def test_errors(self, write_file, content, message) -> None:
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("bad.csv", content))


class TestColumnsByCount:
    def test_three_columns(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3\n"))
        assert cloud.intensity is None
        assert cloud.rgb is None

    def test_four_columns_are_intensity(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 0.25\n4 5 6 1200\n"))
        np.testing.assert_array_equal(cloud.intensity, np.array([0.25, 1200], np.float32))
        assert cloud.rgb is None

    def test_six_columns_are_colours(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 255 128 0\n"))
        np.testing.assert_array_equal(cloud.rgb, [[255, 128, 0]])
        assert cloud.intensity is None

    def test_seven_columns_are_intensity_and_colours(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 77 255 128 0\n"))
        np.testing.assert_array_equal(cloud.intensity, [77])
        np.testing.assert_array_equal(cloud.rgb, [[255, 128, 0]])

    @pytest.mark.parametrize("n_columns", [5, 8, 12])
    def test_other_counts_read_coordinates_only(self, write_file, n_columns) -> None:
        row = " ".join(str(v) for v in range(1, n_columns + 1))
        cloud = read_cloud(write_file("a.xyz", f"{row}\n"))
        np.testing.assert_array_equal(cloud.world, [[1, 2, 3]])
        assert cloud.intensity is None
        assert cloud.rgb is None

    def test_normals_are_not_mistaken_for_colours(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 0.6 -0.8 0\n4 5 6 0 0 1\n"))
        assert cloud.rgb is None

    def test_16_bit_colours_are_scaled(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 65535 32768 0\n4 5 6 257 512 65280\n"))
        np.testing.assert_array_equal(cloud.rgb, [[255, 128, 0], [1, 2, 255]])

    def test_normalised_colours_are_scaled(self, write_file) -> None:
        cloud = read_cloud(write_file("a.xyz", "1 2 3 0.5 1 0\n4 5 6 0.2 0.4 0.6\n"))
        np.testing.assert_array_equal(cloud.rgb, [[128, 255, 0], [51, 102, 153]])

    def test_named_colours_out_of_range_are_an_error(self, write_file) -> None:
        with pytest.raises(
            CloudFormatError, match=r"Colour values must lie within 0–255 .* -1 to 300"
        ):
            read_cloud(write_file("a.csv", "x,y,z,r,g,b\n1,2,3,-1,0,300\n"))


class TestMalformedData:
    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("1 2 3\n4 abc 6\n", r"^Line 2: 'abc' in column 2 is not a number\.$"),
            (
                "x y z\n1 2 3\n\n# note\n4 5\n",
                r"^Line 5: found 2 value\(s\), but each point needs at least 3",
            ),
            ("1;2;3\n4;5;6,5,7\n", r"^Line 2: '6,5,7' in column 3 is not a number"),
            ("1 2 3\n" * 30 + "1 2 x\n", r"^Line 31: 'x' in column 3 is not a number"),
            ("1 2 3\n4 5 6\n7\n", r"^Line 3: found 1 value\(s\)"),
            ("1 2 abc\n", r"^Line 1: 'abc' in column 3 is not a number"),
            ("1 2\n3 4\n", r"^Line 1: found 2 value\(s\), but each point needs at least 3"),
            ("x y z i\n1 2 3 4\n5 6 7 eight\n", r"^Line 3: 'eight' in column 4"),
        ],
    )
    def test_errors_name_the_line(self, write_file, content, message) -> None:
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("bad.xyz", content))

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (
                "x;y;z\n1,5;4.474.000,25;3\n",
                r"^Line 2: '4\.474\.000,25' in column 2 is not a number",
            ),
            ("1,5;2,5;3\n4,5;4.474.000,25;6\n", r"^Line 2: '4\.474\.000,25' in column 2"),
            ("x;y;z\n1,5;2,5;3\n" + "1;2;3\n" * 25 + "4,5;bad;6\n", r"^Line 28: 'bad' in column 2"),
        ],
    )
    def test_decimal_comma_errors_quote_the_file(self, write_file, content, message) -> None:
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("bad.csv", content))

    def test_binary_file(self, write_file) -> None:
        with pytest.raises(CloudFormatError, match="binary file, not a text point cloud"):
            read_cloud(write_file("scan.xyz", b"\x00\x01\x02garbage\x00" * 10))

    def test_non_numeric_garbage(self, write_file) -> None:
        with pytest.raises(CloudFormatError, match="neither numeric data nor a header"):
            read_cloud(write_file("page.txt", "<html><body>Not found</body></html>\n"))


class TestEncodings:
    @pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "latin-1"])
    def test_encodings(self, write_file, encoding) -> None:
        text = "# Zanja Nº 3 – año 2024\nX Y Z\n1.5 2.25 3\n4 5.5 6.75\n"
        data = text.encode(encoding, errors="replace")
        np.testing.assert_array_equal(read_cloud(write_file("a.txt", data)).world, XYZ)

    def test_bom_before_data(self, write_file) -> None:
        data = codecs.BOM_UTF8 + b"1.5;2.25;3\n4;5.5;6.75\n"
        np.testing.assert_array_equal(read_cloud(write_file("a.csv", data)).world, XYZ)

    def test_utf16_with_decimal_comma(self, write_file) -> None:
        data = "x;y;z\n1,5;2,25;3\n4;5,5;6,75\n".encode("utf-16")
        np.testing.assert_array_equal(read_cloud(write_file("a.csv", data)).world, XYZ)


class TestLeicaPts:
    def test_count_line_and_intensity_normalisation(self, write_file) -> None:
        content = "3\n1 2 3 -2048 10 20 30\n4 5 6 0 40 50 60\n7 8 9 2047 70 80 90\n"
        cloud = read_cloud(write_file("scan.pts", content))
        np.testing.assert_array_equal(cloud.world, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        np.testing.assert_array_equal(cloud.intensity, [0, 32768, 65520])
        np.testing.assert_array_equal(cloud.rgb, [[10, 20, 30], [40, 50, 60], [70, 80, 90]])

    def test_xyz_and_intensity_only(self, write_file) -> None:
        cloud = read_cloud(write_file("scan.pts", "2\n1 2 3 -100\n4 5 6 100\n"))
        np.testing.assert_array_equal(cloud.intensity, [(2048 - 100) * 16, (2048 + 100) * 16])

    def test_intensities_outside_the_pts_range_are_kept(self, write_file) -> None:
        cloud = read_cloud(write_file("scan.pts", "2\n1 2 3 0.5\n4 5 6 3000\n"))
        np.testing.assert_array_equal(cloud.intensity, [0.5, 3000])

    def test_other_suffixes_keep_raw_intensities(self, write_file) -> None:
        cloud = read_cloud(write_file("scan.txt", "2\n1 2 3 -2048\n4 5 6 2047\n"))
        np.testing.assert_array_equal(cloud.intensity, [-2048, 2047])

    def test_multiple_scans(self, write_file) -> None:
        blocks = ["2", "1 2 3 0", "4 5 6 0", "1", "7 8 9 0", "", "3"] + ["1 1 1 0"] * 3
        cloud = read_cloud(write_file("scans.pts", "\n".join(blocks) + "\n"))
        assert len(cloud) == 6
        np.testing.assert_array_equal(cloud.world[2], [7, 8, 9])

    def test_many_scans_with_short_blocks(self, write_file) -> None:
        rows = itertools.chain.from_iterable(["1", f"{i} {i} {i} 5"] for i in range(40))
        cloud = read_cloud(write_file("scans.pts", "\n".join(rows) + "\n"))
        np.testing.assert_array_equal(cloud.world[:, 0], np.arange(40))

    @pytest.mark.parametrize(
        ("content", "declared", "found"),
        [
            ("5\n1 2 3 0\n4 5 6 0\n", 5, 2),
            ("1\n1 2 3 0\n4 5 6 0\n", 1, 2),
            ("1\n1 2 3 0\n2\n4 5 6 0\n", 3, 2),
        ],
    )
    def test_count_mismatch_means_truncation(self, write_file, content, declared, found) -> None:
        message = rf"announces {declared} points but contains {found}\. It may be truncated"
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("scan.pts", content))

    def test_count_line_in_other_formats_is_an_error_in_the_body(self, write_file) -> None:
        with pytest.raises(CloudFormatError, match=r"^Line 4: found 1 value\(s\)"):
            read_cloud(write_file("scan.xyz", "2\n1 2 3\n4 5 6\n1\n7 8 9\n"))


class TestWriter:
    def test_file_layout(self, tmp_path) -> None:
        cloud = PointCloud.from_world(
            np.array([[440012.12344, 4474003.5, 650.0], [440013.0, 4474004.25, -1.00004]]),
            crs="EPSG:25830",
            intensity=np.array([0.1, 1200.0]),
            rgb=np.array([[255, 0, 7], [1, 2, 3]]),
        )
        write_cloud(cloud, tmp_path / "out.xyz", labels=np.array([4, 0], np.uint8))
        assert (tmp_path / "out.xyz").read_text().splitlines() == [
            "# crs EPSG:25830",
            "# x y z intensity r g b label",
            "440012.1234 4474003.5000 650.0000 0.100000001 255 0 7 4",
            "440013.0000 4474004.2500 -1.0000 1200 1 2 3 0",
        ]

    def test_minimal_layout(self, tmp_path) -> None:
        write_cloud(PointCloud.from_world(np.array([[1.0, 2.0, 3.0]])), tmp_path / "out.xyz")
        assert (tmp_path / "out.xyz").read_text() == "# x y z\n1.0000 2.0000 3.0000\n"

    @pytest.mark.parametrize(
        ("intensity", "rgb", "labels"), list(itertools.product([False, True], repeat=3))
    )
    def test_round_trip(self, tmp_path, make_cloud, make_labels, intensity, rgb, labels) -> None:
        cloud = make_cloud(intensity=intensity, rgb=rgb)
        point_labels = make_labels(len(cloud)) if labels else None
        write_cloud(cloud, tmp_path / "scan.xyz", labels=point_labels)
        back = read_cloud(tmp_path / "scan.xyz")
        assert back.crs == "EPSG:25830"
        np.testing.assert_allclose(back.world, cloud.world, rtol=0, atol=5.0001e-5)
        np.testing.assert_array_equal(back.offset, np.floor(cloud.world.min(axis=0)) * [1, 1, 0])
        if intensity:
            np.testing.assert_array_equal(back.intensity, cloud.intensity)
        else:
            assert back.intensity is None
        if rgb:
            np.testing.assert_array_equal(back.rgb, cloud.rgb)
        else:
            assert back.rgb is None
        stored = read_labels(tmp_path / "scan.xyz")
        if labels:
            np.testing.assert_array_equal(stored, point_labels)
        else:
            assert stored is None

    def test_float32_intensities_round_trip_exactly(self, tmp_path) -> None:
        intensity = np.array([0.1, 1 / 3, 3.4028235e38, 1e-45, -0.0, 65535.0], np.float32)
        cloud = PointCloud.from_world(np.zeros((6, 3)), intensity=intensity)
        write_cloud(cloud, tmp_path / "a.xyz")
        np.testing.assert_array_equal(read_cloud(tmp_path / "a.xyz").intensity, intensity)
