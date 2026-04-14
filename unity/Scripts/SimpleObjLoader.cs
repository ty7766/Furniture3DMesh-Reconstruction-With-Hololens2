// SimpleObjLoader.cs
// OBJ 파일을 Unity 런타임에서 파싱해 Mesh로 반환.
// earthquake_scan_v4 파이프라인 출력 OBJ 전용 (v/vn/f 토큰만 처리).
//
// 사용법:
//   Mesh m = SimpleObjLoader.LoadFromFile("output/meshes/chair_00.obj");

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

public static class SimpleObjLoader
{
    /// <summary>OBJ 파일을 읽어 Unity Mesh 반환. 실패 시 null.</summary>
    public static Mesh LoadFromFile(string filePath)
    {
        if (!File.Exists(filePath))
        {
            Debug.LogError($"[ObjLoader] 파일 없음: {filePath}");
            return null;
        }

        var verts   = new List<Vector3>();
        var normals = new List<Vector3>();

        // face 토큰: (vertex_idx_1based, normal_idx_1based)
        var faceVerts  = new List<int>();
        var faceNormals = new List<int>();
        bool hasNormals = false;

        foreach (var rawLine in File.ReadLines(filePath))
        {
            string line = rawLine.Trim();
            if (line.Length == 0 || line[0] == '#') continue;

            if (line.StartsWith("vn ", StringComparison.Ordinal))
            {
                var n = ParseVec3(line, 3);
                normals.Add(n);
                hasNormals = true;
            }
            else if (line.StartsWith("v ", StringComparison.Ordinal))
            {
                verts.Add(ParseVec3(line, 2));
            }
            else if (line.StartsWith("f ", StringComparison.Ordinal))
            {
                // f 토큰들을 팬 삼각형분할
                var tokens = line.Substring(2).Trim()
                                 .Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                for (int i = 1; i < tokens.Length - 1; i++)
                {
                    ParseFaceTok(tokens[0],   faceVerts, faceNormals);
                    ParseFaceTok(tokens[i],   faceVerts, faceNormals);
                    ParseFaceTok(tokens[i+1], faceVerts, faceNormals);
                }
            }
        }

        if (faceVerts.Count == 0)
        {
            Debug.LogWarning($"[ObjLoader] 삼각형 없음: {filePath}");
            return null;
        }

        // Unity Mesh 구성 — 각 삼각형 꼭짓점을 독립 정점으로 전개
        int count = faceVerts.Count;
        var meshVerts   = new Vector3[count];
        var meshNormals = new Vector3[count];
        var indices     = new int[count];

        for (int i = 0; i < count; i++)
        {
            meshVerts[i] = verts[faceVerts[i] - 1];
            if (hasNormals && faceNormals[i] > 0)
                meshNormals[i] = normals[faceNormals[i] - 1];
            indices[i] = i;
        }

        var mesh = new Mesh { name = Path.GetFileNameWithoutExtension(filePath) };
        // 정점 수가 65535 초과할 수 있으므로 32비트 인덱스 사용
        mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        mesh.vertices    = meshVerts;
        mesh.triangles   = indices;

        if (hasNormals)
            mesh.normals = meshNormals;
        else
            mesh.RecalculateNormals();

        mesh.RecalculateBounds();
        return mesh;
    }

    // ── 내부 헬퍼 ──────────────────────────────

    private static Vector3 ParseVec3(string line, int startIdx)
    {
        // startIdx: 'v ' = 2, 'vn ' = 3
        var parts = line.Substring(startIdx).Trim()
                        .Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
        return new Vector3(
            float.Parse(parts[0], CultureInfo.InvariantCulture),
            float.Parse(parts[1], CultureInfo.InvariantCulture),
            float.Parse(parts[2], CultureInfo.InvariantCulture)
        );
    }

    private static void ParseFaceTok(string tok, List<int> vList, List<int> nList)
    {
        // 형식: v  /  v/vt  /  v//vn  /  v/vt/vn
        var parts = tok.Split('/');
        vList.Add(int.Parse(parts[0], CultureInfo.InvariantCulture));

        int nIdx = 0;
        if (parts.Length >= 3 && parts[2].Length > 0)
            nIdx = int.Parse(parts[2], CultureInfo.InvariantCulture);
        nList.Add(nIdx);
    }
}
