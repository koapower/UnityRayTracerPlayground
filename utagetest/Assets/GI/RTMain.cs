using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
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
    private ComputeBuffer _tlasBuffer;
    private RenderTexture _target;
    private RenderTexture _hdrBuffer;
    private ComputeBuffer _partialBuffer;
    private ComputeBuffer _lwaBuffer;
    private int _kernelLogAvg;
    private int _kernelToneMap;
    private int _triangleCount;
    private int _lightCount;
    private int _instanceCount;
    private Texture2D _atlasTexture;

    // Cached references for per-frame dynamic updates
    private MeshFilter[] _cachedFilters;
    private Light[]      _cachedLights;
    private int[]        _blasRootNodes;
    private int[]        _triOffsets;
    private int[]        _materialIndices;

    [Header("Tone Reproduction")]
    public int   toneMode      = 0;      // 0=Ward  1=Reinhard(const key)  2=Reinhard(pixel key)
    public float ldMax         = 100f;   // Ward: max display luminance (cd/m²)
    public float reinhardA     = 0.18f;  // Reinhard: key value
    public float reinhardWhite = 4.0f;   // Reinhard: white point Lwhite

    private float _deltaTime = 0.0f;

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
        public int triStart;    // leaf: first triangle index (relative to inst.triOffset)
        public int triCount;    // leaf: number of triangles; 0 = internal node
        public float pad0;
        public float pad1;
    }

    // TLAS instance — one per MeshFilter. Updated every frame with current transform.
    // Total: 64 + 64 + 4 + 4 + 4 + 4 = 144 bytes
    struct TLASInstance
    {
        public Matrix4x4 worldToLocal;  // transforms ray origin/dir to object space
        public Matrix4x4 normalMatrix;  // = worldToLocal.transpose — transforms normals to world space
        public int blasRootNode;        // index of this object's BLAS root in global _bvhBuffer
        public int triOffset;           // start index of this object's triangles in global _meshBuffer
        public int materialIndex;       // index in _materialBuffer
        public float pad;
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
        UpdateDynamicBuffers();
        Render();
    }

    // Uploads light positions and TLAS instance transforms to GPU every frame.
    private void UpdateDynamicBuffers()
    {
        // Update light positions / colors / intensities
        var lightSources = new LightSource[_lightCount];
        for (int i = 0; i < _cachedLights.Length; i++)
        {
            var l = _cachedLights[i];
            lightSources[i] = new LightSource
            {
                position  = l.transform.position,
                intensity = l.intensity,
                color     = new Vector3(l.color.r, l.color.g, l.color.b)
            };
        }
        if (_lightCount > 0)
            _lightBuffer.SetData(lightSources);

        // Update TLAS instance transforms (worldToLocal + normalMatrix)
        var instances = new TLASInstance[_instanceCount];
        for (int i = 0; i < _cachedFilters.Length; i++)
        {
            Matrix4x4 w2l = _cachedFilters[i].transform.worldToLocalMatrix;
            instances[i] = new TLASInstance
            {
                worldToLocal  = w2l,
                normalMatrix  = w2l.transpose,   // (M^{-1})^T = worldToLocal^T
                blasRootNode  = _blasRootNodes[i],
                triOffset     = _triOffsets[i],
                materialIndex = _materialIndices[i],
                pad           = 0
            };
        }
        if (_instanceCount > 0)
            _tlasBuffer.SetData(instances);
    }

    private void BuildBuffers()
    {
        List<Triangle>    triangles       = new List<Triangle>();
        List<Material>    materials       = new List<Material>();
        List<LightSource> lightSources    = new List<LightSource>();
        List<Texture2D>   distinctTextures= new List<Texture2D>();
        List<BVHNode>     bvhNodes        = new List<BVHNode>();
        List<TLASInstance> tlasInstances  = new List<TLASInstance>();
        List<int> blasRootNodesList       = new List<int>();
        List<int> triOffsetsList          = new List<int>();
        List<int> materialIndicesList     = new List<int>();

        MeshFilter[] filters = FindObjectsByType<MeshFilter>(FindObjectsSortMode.None);
        Light[]      lights  = FindObjectsByType<Light>(FindObjectsSortMode.None);

        // --- Pack texture atlas ---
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

        // --- Build per-object BLAS + materials ---
        int objectIndex = 0;
        foreach (var filter in filters)
        {
            Mesh mesh = filter.sharedMesh;
            if (mesh == null) { objectIndex++; continue; }

            int[]     indices  = mesh.triangles;
            Vector3[] verts    = mesh.vertices;
            Vector4[] tangents = mesh.tangents;
            Vector2[] uvs      = mesh.uv;
            Vector3[] normals  = mesh.normals;

            // --- Material ---
            Material mat;
            if (filter.TryGetComponent<RTMaterial>(out var rtMat))
            {
                mat = new Material
                {
                    materialType  = (int)rtMat.materialType,
                    ambient       = new Vector3(rtMat.ambient.r,   rtMat.ambient.g,   rtMat.ambient.b),
                    diffuse       = new Vector3(rtMat.diffuse.r,   rtMat.diffuse.g,   rtMat.diffuse.b),
                    specular      = new Vector3(rtMat.specular.r,  rtMat.specular.g,  rtMat.specular.b),
                    ka            = rtMat.kAmbient,
                    kd            = rtMat.kDiffuse,
                    ks            = rtMat.kSpecular,
                    shininess     = rtMat.shininess,
                    nu            = rtMat.nu,
                    nv            = rtMat.nv,
                    kReflection   = rtMat.kReflection,
                    kTransmission = rtMat.kTransmission,
                    checkerBoardColorA     = new Vector3(rtMat.checkerBoardColorA.r, rtMat.checkerBoardColorA.g, rtMat.checkerBoardColorA.b),
                    checkerBoardColorB     = new Vector3(rtMat.checkerBoardColorB.r, rtMat.checkerBoardColorB.g, rtMat.checkerBoardColorB.b),
                    checkerBoardFrequency  = rtMat.checkerBoardFrequency,
                    ior           = rtMat.ior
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
                    ambient  = Vector3.one,
                    diffuse  = Vector3.one,
                    specular = Vector3.one,
                    ka = 0.1f, kd = 0.7f, ks = 0.2f,
                    shininess = 10.0f, nu = 10.0f, nv = 10.0f
                };
            }
            materials.Add(mat);

            // --- Build local-space triangles for this object ---
            int triOffset = triangles.Count;
            List<Triangle> localTriangles = new List<Triangle>();

            for (int i = 0; i < indices.Length; i += 3)
            {
                int i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
                localTriangles.Add(new Triangle
                {
                    // Vertices in LOCAL (object) space — no world transform applied
                    v0 = verts[i0],
                    v1 = verts[i1],
                    v2 = verts[i2],
                    // Tangents in local space
                    t0 = tangents.Length > 0 ? new Vector3(tangents[i0].x, tangents[i0].y, tangents[i0].z).normalized : Vector3.right,
                    t1 = tangents.Length > 0 ? new Vector3(tangents[i1].x, tangents[i1].y, tangents[i1].z).normalized : Vector3.right,
                    t2 = tangents.Length > 0 ? new Vector3(tangents[i2].x, tangents[i2].y, tangents[i2].z).normalized : Vector3.right,
                    // UVs (unchanged)
                    uv0 = uvs.Length > 0 ? uvs[i0] : Vector2.zero,
                    uv1 = uvs.Length > 0 ? uvs[i1] : Vector2.zero,
                    uv2 = uvs.Length > 0 ? uvs[i2] : Vector2.zero,
                    // Normals in local space — mesh.normals are already in object space
                    n0 = normals.Length > 0 ? normals[i0].normalized : Vector3.up,
                    n1 = normals.Length > 0 ? normals[i1].normalized : Vector3.up,
                    n2 = normals.Length > 0 ? normals[i2].normalized : Vector3.up,
                    materialIndex = objectIndex  // global material index
                });
            }

            if (localTriangles.Count == 0) { objectIndex++; continue; }

            // --- Build BLAS for this object (local-space BVH) ---
            int blasOffset = bvhNodes.Count;
            List<BVHNode> blasNodes = BuildBVH(ref localTriangles);
            // blasNodes has local child indices [0..blasNodes.Count). Offset them to global space.
            foreach (var node in blasNodes)
            {
                bvhNodes.Add(new BVHNode
                {
                    aabbMin    = node.aabbMin,
                    aabbMax    = node.aabbMax,
                    leftChild  = node.leftChild  >= 0 ? node.leftChild  + blasOffset : -1,
                    rightChild = node.rightChild >= 0 ? node.rightChild + blasOffset : -1,
                    triStart   = node.triStart,   // relative to inst.triOffset; GPU adds triOffset
                    triCount   = node.triCount,
                    pad0 = 0, pad1 = 0
                });
            }

            // Append reordered local triangles to global list
            triangles.AddRange(localTriangles);

            // --- TLAS instance (initial transform; updated per-frame in UpdateDynamicBuffers) ---
            Matrix4x4 w2l = filter.transform.worldToLocalMatrix;
            tlasInstances.Add(new TLASInstance
            {
                worldToLocal  = w2l,
                normalMatrix  = w2l.transpose,
                blasRootNode  = blasOffset,
                triOffset     = triOffset,
                materialIndex = objectIndex,
                pad           = 0
            });
            blasRootNodesList.Add(blasOffset);
            triOffsetsList.Add(triOffset);
            materialIndicesList.Add(objectIndex);

            objectIndex++;
        }

        // --- Lights (initial state; updated per-frame) ---
        foreach (var light in lights)
        {
            lightSources.Add(new LightSource
            {
                position  = light.transform.position,
                intensity = light.intensity,
                color     = new Vector3(light.color.r, light.color.g, light.color.b)
            });
        }

        // Cache for per-frame dynamic updates
        _cachedFilters   = filters;
        _cachedLights    = lights;
        _blasRootNodes   = blasRootNodesList.ToArray();
        _triOffsets      = triOffsetsList.ToArray();
        _materialIndices = materialIndicesList.ToArray();
        _instanceCount   = tlasInstances.Count;
        _triangleCount   = triangles.Count;
        _lightCount      = lights.Length;

        // --- Create GPU buffers ---
        int matStride  = Marshal.SizeOf(typeof(Material));
        int triStride  = Marshal.SizeOf(typeof(Triangle));
        int lgtStride  = Marshal.SizeOf(typeof(LightSource));
        int bvhStride  = Marshal.SizeOf(typeof(BVHNode));
        int tlasStride = Marshal.SizeOf(typeof(TLASInstance));

        _materialBuffer = new ComputeBuffer(Mathf.Max(1, materials.Count), matStride);
        _materialBuffer.SetData(materials.ToArray());

        _meshBuffer = new ComputeBuffer(Mathf.Max(1, _triangleCount), triStride);
        if (_triangleCount > 0) _meshBuffer.SetData(triangles.ToArray());

        _lightBuffer = new ComputeBuffer(Mathf.Max(1, _lightCount), lgtStride);
        if (_lightCount > 0) _lightBuffer.SetData(lightSources.ToArray());

        _bvhBuffer = new ComputeBuffer(Mathf.Max(1, bvhNodes.Count), bvhStride);
        if (bvhNodes.Count > 0) _bvhBuffer.SetData(bvhNodes.ToArray());

        _tlasBuffer = new ComputeBuffer(Mathf.Max(1, _instanceCount), tlasStride);
        if (_instanceCount > 0) _tlasBuffer.SetData(tlasInstances.ToArray());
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
        Vector3 bMin = new Vector3(float.MaxValue,  float.MaxValue,  float.MaxValue);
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
            if (centroid < mid) { l++; }
            else { int tmp = perm[l]; perm[l] = perm[r]; perm[r] = tmp; r--; }
        }

        int split = l;
        if (split == start || split == end) split = (start + end) / 2;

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
        rayTracerShader.SetMatrix("_CameraToWorld",       cam.cameraToWorldMatrix);
        rayTracerShader.SetVector("_WorldSpaceCameraPos", cam.transform.position);
        rayTracerShader.SetFloat("_FocalLength",  f);
        rayTracerShader.SetFloat("_AspectRatio",  (float)Screen.width / Screen.height);
        rayTracerShader.SetBuffer(kernel, "_Triangles",     _meshBuffer);
        rayTracerShader.SetBuffer(kernel, "_Materials",     _materialBuffer);
        rayTracerShader.SetBuffer(kernel, "_LightSources",  _lightBuffer);
        rayTracerShader.SetBuffer(kernel, "_BVHNodes",      _bvhBuffer);
        rayTracerShader.SetBuffer(kernel, "_TLASInstances", _tlasBuffer);
        rayTracerShader.SetInt("_TriangleCount", _triangleCount);
        rayTracerShader.SetInt("_LightCount",    _lightCount);
        rayTracerShader.SetInt("_InstanceCount", _instanceCount);
        rayTracerShader.SetVector("_Time", new Vector4(Time.time / 20f, Time.time, Time.time * 2f, Time.time * 3f));
        rayTracerShader.SetInt("_NumGroupsX", gx);
        rayTracerShader.SetInt("_NumGroups",  gx * gy);
        rayTracerShader.SetTexture(kernel, "_HDRBuffer",    _hdrBuffer);
        rayTracerShader.SetBuffer(kernel, "_PartialBuffer", _partialBuffer);
        rayTracerShader.SetBuffer(kernel, "_LwaBuffer",     _lwaBuffer);
        if (_atlasTexture != null)
            rayTracerShader.SetTexture(kernel, "_MainTexAtlas", _atlasTexture);
        rayTracerShader.Dispatch(kernel, gx, gy, 1);

        // --- Kernel 2: CSLogAvg — reduce partial sums → Lwa ---
        rayTracerShader.SetBuffer(_kernelLogAvg, "_PartialBuffer", _partialBuffer);
        rayTracerShader.SetBuffer(_kernelLogAvg, "_LwaBuffer",     _lwaBuffer);
        rayTracerShader.Dispatch(_kernelLogAvg, 1, 1, 1);

        // --- Kernel 3: CSToneMap — tone map _HDRBuffer → Result ---
        rayTracerShader.SetInt("_ToneMode",        toneMode);
        rayTracerShader.SetFloat("_LdMax",         ldMax);
        rayTracerShader.SetFloat("_ReinhardA",     reinhardA);
        rayTracerShader.SetFloat("_ReinhardWhite", reinhardWhite);
        rayTracerShader.SetTexture(_kernelToneMap, "_HDRBuffer", _hdrBuffer);
        rayTracerShader.SetBuffer(_kernelToneMap,  "_LwaBuffer", _lwaBuffer);
        rayTracerShader.SetTexture(_kernelToneMap, "Result",     _target);
        rayTracerShader.Dispatch(_kernelToneMap, gx, gy, 1);
    }

    void OnDestroy()
    {
        ReleaseBuffers();
    }

    void ReleaseBuffers()
    {
        if (_materialBuffer != null) { _materialBuffer.Release(); _materialBuffer = null; }
        if (_meshBuffer     != null) { _meshBuffer.Release();     _meshBuffer     = null; }
        if (_lightBuffer    != null) { _lightBuffer.Release();    _lightBuffer    = null; }
        if (_bvhBuffer      != null) { _bvhBuffer.Release();      _bvhBuffer      = null; }
        if (_tlasBuffer     != null) { _tlasBuffer.Release();     _tlasBuffer     = null; }
        if (_partialBuffer  != null) { _partialBuffer.Release();  _partialBuffer  = null; }
        if (_lwaBuffer      != null) { _lwaBuffer.Release();      _lwaBuffer      = null; }
        if (_hdrBuffer      != null) { _hdrBuffer.Release();      _hdrBuffer      = null; }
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

        // Tone mode selector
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

        // Per-mode parameters
        if (toneMode == 3)
        {
            GUI.Label(new Rect(x, y, 370, rowH), "Raw HDR output — no tone mapping", labelStyle);
        }
        else if (toneMode == 0)
        {
            GUI.Label(new Rect(x, y, 160, rowH), $"LdMax: {ldMax:F0} cd/m²", labelStyle);
            ldMax = GUI.HorizontalSlider(new Rect(x + 165, y + 6, 200, 18), ldMax, 10f, 500f);
        }
        else
        {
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
