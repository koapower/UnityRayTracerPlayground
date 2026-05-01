using UnityEngine;

public class RTMaterial : MonoBehaviour
{
    public Texture2D mainTexture;
    public MaterialType materialType;
    public Color ambient;
    public Color diffuse;
    public Color specular;
    public float kAmbient;
    public float kDiffuse;
    public float kSpecular;
    public float kReflection;
    public float kTransmission;
    public float shininess;
    public float nu;
    public float nv;
    [Header("CheckerBoard")]
    public Color checkerBoardColorA;
    public Color checkerBoardColorB;
    public Vector2 checkerBoardFrequency;
    public float ior;
}

public enum MaterialType
{
    Default = 0,
    CheckerBoard = 1,
    Mandelbrot = 2,
    Brick = 3,
    Image = 4,
}
