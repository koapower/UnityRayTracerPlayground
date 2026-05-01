using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.UI;

public class RTMain : MonoBehaviour
{
    public Camera cam;
    public ComputeShader rayTracerShader;
    public RawImage outputImage;
    private ComputeBuffer _meshBuffer;
    private ComputeBuffer _materialBuffer;
    private ComputeBuffer _lightBuffer;
    private ComputeBuffer _bvhBuffer;
    private RenderTexture _target;
    private RenderTexture _hdrBuffer;
    private ComputeBuffer _partialBuffer;
    private ComputeBuffer _lwaBuffer;
    private int _kernelLogAvg;
    private int _kernelToneMap;
    private int _triangleCount;
    private int _lightCount;
    private Texture2D _atlasTexture;

    [Header("Tone Reproduction")]
    public int   toneMode      = 0;      // 0=Ward  1=Reinhard(const key)  2=Reinhard(pixel key)
    public float ldMax         = 100f;   // Ward: max display luminance (cd/m²)
    public float reinhardA     = 0.18f;  // Reinhard: key value
    public float reinhardWhite = 4.0f;   // Reinhard: white point Lwhite

    private float _deltaTime = 0.0f;
    private float _updateInterval = 0.5f;
    private float _timer = 0.0f;

    struct Triangle
    {
        public Vector3 v0, v1, v2;
        public Vector3 t0, t1, t2;
        public Vector2 uv0, uv1, uv2;
        public Vector3 n0, n1, n2;
        public int materialIndex;
        public float padding;
    }

    struct Material
    {
        public Vector4 uvRect;
        public int materialType;
        public Vector3 ambient;
        public float ka;
        public Vector3 diffuse;
        public float kd;
        public Vector3 specular;
        public float ks;
        public float shininess;
        public float nu;
        public float nv;
        public float kReflection;
        public float kTransmission;

        public Vector3 checkerBoardColorA;
        public Vector3 checkerBoardColorB;
        public Vector2 checkerBoardFrequency;

        public float ior;
    }

    struct LightSource
    {
        public Vector3 position;
        public float intensity;
        public Vector3 color;
        public float padding;
    }

    // Flat BVH node — 48 bytes, matches HLSL BVHNode exactly
    struct BVHNode
    {
        public Vector3 aabbMin;
        public int leftChild;   // index of left child; -1 if leaf
        public Vector3 aabbMax;
        public int rightChild;  // index of right child; -1 if leaf
        public int triStart;    // leaf: first triangle index in _Triangles
        public int triCount;    // leaf: number of triangles; 0 = internal node
        public float pad0;
        public float pad1;
    }

    void Start()
    {
        _kernelLogAvg  = rayTracerShader.FindKernel("CSLogAvg");
        _kernelToneMap = rayTracerShader.FindKernel("CSToneMap");
        _lwaBuffer     = new ComputeBuffer(1, sizeof(float));
        BuildBuffers();
    }

    private void Update()
    {
        _deltaTime += (Time.unscaledDeltaTime - _deltaTime) * 0.1f;
        _timer += Time.unscaledDeltaTime;
        if (_timer > _updateInterval)
            _timer = 0.0f;
        Render();
    }

    private void BuildBuffers()
    {
        List<Triangle> triangles = new List<Triangle>();
        List<Material> materials = new List<Material>();
        List<LightSource> lightSources = new List<LightSource>();
        List<Texture2D> distinctTextures = new List<Texture2D>();
        MeshFilter[] filters = FindObjectsByType<MeshFilter>(FindObjectsSortMode.None);
        Light[] lights = FindObjectsByType<Light>(FindObjectsSortMode.None);

        foreach (var filter in filters)
        {
            if (filter.TryGetComponent<RTMaterial>(out var rtMat) && rtMat.mainTexture != null)
            {
                if (!distinctTextures.Contains(rtMat.mainTexture))
                    distinctTextures.Add(rtMat.mainTexture);
            }
        }
        Rect[] uvRects = null;
        if (distinctTextures.Count > 0)
        {
            _atlasTexture = new Texture2D(2048, 2048);
            uvRects = _atlasTexture.PackTextures(distinctTextures.ToArray(), 2, 4096);
            _atlasTexture.Apply();
        }

        var objectIndex = 0;
        foreach (var filter in filters)
        {
            Mesh mesh = filter.sharedMesh;
            int[] indices = mesh.triangles;
            Vector3[] verts = mesh.vertices;
            Vector4[] tangents = mesh.tangents;
            Vector2[] uvs = mesh.uv;
            Vector3[] normals = mesh.normals;
            Matrix4x4 lToW = filter.transform.localToWorldMatrix;
            Matrix4x4 normalMatrix = lToW.inverse.transpose;

            Material mat;
            if (filter.TryGetComponent<RTMaterial>(out var rtMat))
            {
                mat = new Material
                {
                    materialType = (int)rtMat.materialType,
                    ambient = new Vector3(rtMat.ambient.r, rtMat.ambient.g, rtMat.ambient.b),
                    diffuse = new Vector3(rtMat.diffuse.r, rtMat.diffuse.g, rtMat.diffuse.b),
                    specular = new Vector3(rtMat.specular.r, rtMat.specular.g, rtMat.specular.b),
                    ka = rtMat.kAmbient,
                    kd = rtMat.kDiffuse,
                    ks = rtMat.kSpecular,
                    shininess = rtMat.shininess,
                    nu = rtMat.nu,
                    nv = rtMat.nv,
                    kReflection = rtMat.kReflection,
                    kTransmission = rtMat.kTransmission,
                    checkerBoardColorA = new Vector3(rtMat.checkerBoardColorA.r, rtMat.checkerBoardColorA.g, rtMat.checkerBoardColorA.b),
                    checkerBoardColorB = new Vector3(rtMat.checkerBoardColorB.r, rtMat.checkerBoardColorB.g, rtMat.checkerBoardColorB.b),
                    checkerBoardFrequency = rtMat.checkerBoardFrequency,
                    ior = rtMat.ior
                };
                if (rtMat.mainTexture != null && uvRects != null)
                {
                    int texIndex = distinctTextures.IndexOf(rtMat.mainTexture);
                    Rect r = uvRects[texIndex];
                    mat.uvRect = new Vector4(r.x, r.y, r.width, r.height);
                }
            }
            else
            {
                mat = new Material
                {
                    materialType = 0,
                    ambient = Vector3.one,
                    diffuse = Vector3.one,
                    specular = Vector3.one,
                    ka = 0.1f,
                    kd = 0.7f,
                    ks = 0.2f,
                    shininess = 10.0f,
                    nu = 10.0f,
                    nv = 10.0f
                };
            }
            materials.Add(mat);

            for (int i = 0; i < indices.Length; i += 3)
            {
                triangles.Add(new Triangle
                {
                    v0 = lToW.MultiplyPoint3x4(verts[indices[i]]),
                    v1 = lToW.MultiplyPoint3x4(verts[indices[i + 1]]),
                    v2 = lToW.MultiplyPoint3x4(verts[indices[i + 2]]),
                    t0 = (tangents.Length > 0) ? lToW.MultiplyVector(new Vector3(tangents[indices[i]].x,     tangents[indices[i]].y,     tangents[indices[i]].z)).normalized     : Vector3.right,
                    t1 = (tangents.Length > 0) ? lToW.MultiplyVector(new Vector3(tangents[indices[i+1]].x,   tangents[indices[i+1]].y,   tangents[indices[i+1]].z)).normalized   : Vector3.right,
                    t2 = (tangents.Length > 0) ? lToW.MultiplyVector(new Vector3(tangents[indices[i+2]].x,   tangents[indices[i+2]].y,   tangents[indices[i+2]].z)).normalized   : Vector3.right,
                    uv0 = (uvs.Length > 0) ? uvs[indices[i]]     : Vector2.zero,
                    uv1 = (uvs.Length > 0) ? uvs[indices[i + 1]] : Vector2.zero,
                    uv2 = (uvs.Length > 0) ? uvs[indices[i + 2]] : Vector2.zero,
                    n0 = (normals.Length > 0) ? normalMatrix.MultiplyVector(normals[indices[i]]).normalized     : Vector3.up,
                    n1 = (normals.Length > 0) ? normalMatrix.MultiplyVector(normals[indices[i+1]]).normalized   : Vector3.up,
                    n2 = (normals.Length > 0) ? normalMatrix.MultiplyVector(normals[indices[i+2]]).normalized   : Vector3.up,
                    materialIndex = objectIndex
                });
            }
            objectIndex++;
        }

        // Build BVH on CPU; also reorders the triangles list to match leaf ranges
        List<BVHNode> bvhNodes = BuildBVH(ref triangles);
        _triangleCount = triangles.Count;

        foreach (var light in lights)
        {
            lightSources.Add(new LightSource
            {
                position = light.transform.position,
                intensity = light.intensity,
                color = new Vector3(light.color.r, light.color.g, light.color.b)
            });
        }
        _lightCount = lightSources.Count;

        _materialBuffer = new ComputeBuffer(materials.Count, System.Runtime.InteropServices.Marshal.SizeOf(typeof(Material)));
        _materialBuffer.SetData(materials.ToArray());
        _meshBuffer = new ComputeBuffer(_triangleCount, System.Runtime.InteropServices.Marshal.SizeOf(typeof(Triangle)));
        _meshBuffer.SetData(triangles.ToArray());
        _lightBuffer = new ComputeBuffer(lights.Length, System.Runtime.InteropServices.Marshal.SizeOf(typeof(LightSource)));
        _lightBuffer.SetData(lightSources.ToArray());
        _bvhBuffer = new ComputeBuffer(bvhNodes.Count, System.Runtime.InteropServices.Marshal.SizeOf(typeof(BVHNode)));
        _bvhBuffer.SetData(bvhNodes.ToArray());
    }

    // Builds a flat BVH over the triangle list using longest-axis midpoint splits.
    // Reorders `triangles` in-place so BVH leaf triStart/triCount refer to contiguous ranges.
    private List<BVHNode> BuildBVH(ref List<Triangle> triangles)
    {
        var nodes = new List<BVHNode>();
        if (triangles.Count == 0) return nodes;

        int[] perm = Enumerable.Range(0, triangles.Count).ToArray();
        BuildNode(triangles, perm, 0, triangles.Count, nodes);

        // Reorder triangles to match the permutation produced during BVH construction
        var reordered = new Triangle[triangles.Count];
        for (int i = 0; i < perm.Length; i++)
            reordered[i] = triangles[perm[i]];
        triangles = new List<Triangle>(reordered);

        return nodes;
    }

    // Recursively builds a BVH node covering perm[start..end).
    // Returns the index of the created node in `nodes`.
    private int BuildNode(List<Triangle> tris, int[] perm, int start, int end, List<BVHNode> nodes)
    {
        int nodeIndex = nodes.Count;
        nodes.Add(default); // placeholder; filled in at the end

        // Compute AABB over all triangles in [start, end)
        Vector3 bMin = new Vector3(float.MaxValue, float.MaxValue, float.MaxValue);
        Vector3 bMax = new Vector3(float.MinValue, float.MinValue, float.MinValue);
        for (int i = start; i < end; i++)
        {
            var tri = tris[perm[i]];
            bMin = Vector3.Min(bMin, Vector3.Min(tri.v0, Vector3.Min(tri.v1, tri.v2)));
            bMax = Vector3.Max(bMax, Vector3.Max(tri.v0, Vector3.Max(tri.v1, tri.v2)));
        }

        int count = end - start;
        const int MAX_LEAF_TRIS = 4;

        if (count <= MAX_LEAF_TRIS)
        {
            nodes[nodeIndex] = new BVHNode
            {
                aabbMin = bMin, aabbMax = bMax,
                leftChild = -1, rightChild = -1,
                triStart = start, triCount = count
            };
            return nodeIndex;
        }

        // Split along the longest AABB axis at the centroid midpoint
        Vector3 extent = bMax - bMin;
        int axis = extent.y > extent.x ? 1 : 0;
        if (extent.z > (axis == 0 ? extent.x : extent.y)) axis = 2;
        float mid = axis == 0 ? (bMin.x + bMax.x) * 0.5f
                  : axis == 1 ? (bMin.y + bMax.y) * 0.5f
                  :             (bMin.z + bMax.z) * 0.5f;

        // Partition perm so all tris with centroid < mid come before those >= mid
        int l = start, r = end - 1;
        while (l <= r)
        {
            var tri = tris[perm[l]];
            float centroid = axis == 0 ? (tri.v0.x + tri.v1.x + tri.v2.x) / 3f
                           : axis == 1 ? (tri.v0.y + tri.v1.y + tri.v2.y) / 3f
                           :             (tri.v0.z + tri.v1.z + tri.v2.z) / 3f;
            if (centroid < mid)
            {
                l++;
            }
            else
            {
                int tmp = perm[l]; perm[l] = perm[r]; perm[r] = tmp;
                r--;
            }
        }

        int split = l;
        // Fallback: prevent degenerate empty children when all centroids are on one side
        if (split == start || split == end)
            split = (start + end) / 2;

        int leftChild  = BuildNode(tris, perm, start, split, nodes);
        int rightChild = BuildNode(tris, perm, split, end,   nodes);

        nodes[nodeIndex] = new BVHNode
        {
            aabbMin = bMin, aabbMax = bMax,
            leftChild = leftChild, rightChild = rightChild,
            triStart = 0, triCount = 0
        };
        return nodeIndex;
    }

    private void Render()
    {
        if (_target == null || _target.width != Screen.width || _target.height != Screen.height)
        {
            if (_target != null) _target.Release();
            _target = new RenderTexture(Screen.width, Screen.height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
            _target.enableRandomWrite = true;
            _target.Create();

            if (_hdrBuffer != null) _hdrBuffer.Release();
            _hdrBuffer = new RenderTexture(Screen.width, Screen.height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
            _hdrBuffer.enableRandomWrite = true;
            _hdrBuffer.Create();

            _partialBuffer?.Release();
            int pgx = Mathf.CeilToInt(Screen.width / 8.0f);
            int pgy = Mathf.CeilToInt(Screen.height / 8.0f);
            _partialBuffer = new ComputeBuffer(pgx * pgy, sizeof(float) * 2);

            if (outputImage != null)
                outputImage.texture = _target;
        }

        float fovRad = cam.fieldOfView * Mathf.Deg2Rad;
        float f = 1.0f / Mathf.Tan(fovRad / 2.0f);

        int gx = Mathf.CeilToInt(Screen.width / 8.0f);
        int gy = Mathf.CeilToInt(Screen.height / 8.0f);

        // --- Kernel 1: CSMain — ray trace + per-tile log-lum partial reduce ---
        int kernel = rayTracerShader.FindKernel("CSMain");
        rayTracerShader.SetMatrix("_CameraToWorld", cam.cameraToWorldMatrix);
        rayTracerShader.SetVector("_WorldSpaceCameraPos", cam.transform.position);
        rayTracerShader.SetFloat("_FocalLength", f);
        rayTracerShader.SetFloat("_AspectRatio", (float)Screen.width / Screen.height);
        rayTracerShader.SetBuffer(kernel, "_Triangles", _meshBuffer);
        rayTracerShader.SetBuffer(kernel, "_Materials", _materialBuffer);
        rayTracerShader.SetBuffer(kernel, "_LightSources", _lightBuffer);
        rayTracerShader.SetBuffer(kernel, "_BVHNodes", _bvhBuffer);
        rayTracerShader.SetInt("_TriangleCount", _triangleCount);
        rayTracerShader.SetInt("_LightCount", _lightCount);
        rayTracerShader.SetVector("_Time", new Vector4(Time.time / 20f, Time.time, Time.time * 2f, Time.time * 3f));
        rayTracerShader.SetInt("_NumGroupsX", gx);
        rayTracerShader.SetInt("_NumGroups", gx * gy);
        rayTracerShader.SetTexture(kernel, "_HDRBuffer", _hdrBuffer);
        rayTracerShader.SetBuffer(kernel, "_PartialBuffer", _partialBuffer);
        rayTracerShader.SetBuffer(kernel, "_LwaBuffer", _lwaBuffer);
        if (_atlasTexture != null)
            rayTracerShader.SetTexture(kernel, "_MainTexAtlas", _atlasTexture);
        rayTracerShader.Dispatch(kernel, gx, gy, 1);

        // --- Kernel 2: CSLogAvg — reduce partial sums → Lwa ---
        rayTracerShader.SetBuffer(_kernelLogAvg, "_PartialBuffer", _partialBuffer);
        rayTracerShader.SetBuffer(_kernelLogAvg, "_LwaBuffer", _lwaBuffer);
        rayTracerShader.Dispatch(_kernelLogAvg, 1, 1, 1);

        // --- Kernel 3: CSToneMap — tone map _HDRBuffer → Result ---
        rayTracerShader.SetInt("_ToneMode", toneMode);
        rayTracerShader.SetFloat("_LdMax", ldMax);
        rayTracerShader.SetFloat("_ReinhardA", reinhardA);
        rayTracerShader.SetFloat("_ReinhardWhite", reinhardWhite);
        rayTracerShader.SetTexture(_kernelToneMap, "_HDRBuffer", _hdrBuffer);
        rayTracerShader.SetBuffer(_kernelToneMap, "_LwaBuffer", _lwaBuffer);
        rayTracerShader.SetTexture(_kernelToneMap, "Result", _target);
        rayTracerShader.Dispatch(_kernelToneMap, gx, gy, 1);
    }

    void OnDestroy()
    {
        ReleaseBuffers();
    }

    void ReleaseBuffers()
    {
        if (_materialBuffer != null) { _materialBuffer.Release(); _materialBuffer = null; }
        if (_meshBuffer != null)     { _meshBuffer.Release();     _meshBuffer = null; }
        if (_lightBuffer != null)    { _lightBuffer.Release();    _lightBuffer = null; }
        if (_bvhBuffer != null)      { _bvhBuffer.Release();      _bvhBuffer = null; }
        if (_partialBuffer != null)  { _partialBuffer.Release();  _partialBuffer = null; }
        if (_lwaBuffer != null)      { _lwaBuffer.Release();      _lwaBuffer = null; }
        if (_hdrBuffer != null)      { _hdrBuffer.Release();      _hdrBuffer = null; }
    }

    void OnGUI()
    {
        GUIStyle labelStyle = new GUIStyle(GUI.skin.label);
        labelStyle.fontSize = 18;
        labelStyle.normal.textColor = Color.white;

        GUIStyle fpsStyle = new GUIStyle(labelStyle);
        fpsStyle.normal.textColor = Color.green;

        GUIStyle btnStyle = new GUIStyle(GUI.skin.button);
        btnStyle.fontSize = 16;

        float x = 10, y = 10, w = 300, rowH = 28;

        // FPS
        float fps = 1.0f / _deltaTime;
        GUI.Label(new Rect(x, y, w, rowH), $"FPS: {fps:0.0}  ({_deltaTime * 1000.0f:0.0} ms)", fpsStyle);
        y += rowH + 6;

        // ── Tone mode selector ──
        GUI.Label(new Rect(x, y, 120, rowH), "Tone Mode:", labelStyle);
        string[] modeLabels = { "Ward", "Reinhard", "Reinhard (px)", "None" };
        for (int i = 0; i < modeLabels.Length; i++)
        {
            GUIStyle s = new GUIStyle(btnStyle);
            s.normal.textColor = (toneMode == i) ? Color.yellow : Color.white;
            if (GUI.Button(new Rect(x + 120 + i * 95, y, 90, rowH), modeLabels[i], s))
                toneMode = i;
        }
        y += rowH + 6;

        // ── Per-mode parameters ──
        if (toneMode == 3)
        {
            GUI.Label(new Rect(x, y, 370, rowH), "Raw HDR output — no tone mapping", labelStyle);
        }
        else if (toneMode == 0)
        {
            // Ward
            GUI.Label(new Rect(x, y, 160, rowH), $"LdMax: {ldMax:F0} cd/m²", labelStyle);
            ldMax = GUI.HorizontalSlider(new Rect(x + 165, y + 6, 200, 18), ldMax, 10f, 500f);
        }
        else
        {
            // Reinhard
            if (toneMode == 1)
            {
                GUI.Label(new Rect(x, y, 160, rowH), $"Key (a): {reinhardA:F3}", labelStyle);
                reinhardA = GUI.HorizontalSlider(new Rect(x + 165, y + 6, 200, 18), reinhardA, 0.01f, 1.0f);
                y += rowH + 4;
            }
            else
            {
                GUI.Label(new Rect(x, y, 370, rowH), "Key (a): center pixel luminance", labelStyle);
                y += rowH + 4;
            }

            GUI.Label(new Rect(x, y, 160, rowH), $"White pt: {reinhardWhite:F2}", labelStyle);
            reinhardWhite = GUI.HorizontalSlider(new Rect(x + 165, y + 6, 200, 18), reinhardWhite, 0.5f, 16.0f);
        }
    }
}
