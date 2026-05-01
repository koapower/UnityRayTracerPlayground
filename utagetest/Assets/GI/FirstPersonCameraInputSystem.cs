using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Minecraft-style first person camera controller using Unity Input System
/// - Mouse: Look around
/// - WASD: Move horizontally (no Y change)
/// - Space: Move up
/// - Shift: Move down
/// </summary>
[RequireComponent(typeof(PlayerInput))]
public class FirstPersonCameraInputSystem : MonoBehaviour
{
    [Header("Movement Settings")]
    [Tooltip("Movement speed in units per second")]
    public float moveSpeed = 5.0f;

    [Tooltip("Sprint speed multiplier")]
    public float sprintMultiplier = 2.0f;

    [Tooltip("Vertical movement speed (Space/Shift)")]
    public float verticalSpeed = 3.0f;

    [Header("Mouse Look Settings")]
    [Tooltip("Mouse sensitivity for looking around")]
    public float mouseSensitivity = 2.0f;

    [Tooltip("Limit vertical look angle")]
    public float maxLookAngle = 90.0f;

    [Header("Smoothing")]
    [Tooltip("Enable smooth camera movement")]
    public bool smoothMovement = false;

    [Tooltip("Movement smoothing factor (lower = smoother)")]
    [Range(0.01f, 0.5f)]
    public float movementSmoothing = 0.1f;

    // Input Actions (assigned automatically from PlayerInput)
    private InputAction moveAction;
    private InputAction lookAction;
    private InputAction moveUpAction;
    private InputAction moveDownAction;
    private InputAction sprintAction;

    // Private variables
    private float rotationX = 0f;
    private float rotationY = 0f;
    private Vector3 currentVelocity = Vector3.zero;
    private PlayerInput playerInput;

    void Awake()
    {
        // Get PlayerInput component
        playerInput = GetComponent<PlayerInput>();

        // Get input actions from the action map
        moveAction = playerInput.actions["Move"];
        lookAction = playerInput.actions["Look"];
        moveUpAction = playerInput.actions["MoveUp"];
        moveDownAction = playerInput.actions["MoveDown"];
        sprintAction = playerInput.actions["Sprint"];
    }

    void Start()
    {
        // Initialize rotation from current transform
        Vector3 currentRotation = transform.eulerAngles;
        rotationY = currentRotation.y;
        rotationX = currentRotation.x;

        // Lock cursor
        Cursor.lockState = CursorLockMode.Locked;
        Cursor.visible = false;
    }

    void Update()
    {
        HandleMouseLook();
        HandleMovement();
    }

    void HandleMouseLook()
    {
        // Only rotate camera if cursor is locked
        if (Cursor.lockState == CursorLockMode.Locked)
        {
            // Get mouse delta from input action
            Vector2 lookDelta = lookAction.ReadValue<Vector2>();

            // Apply sensitivity
            float mouseX = lookDelta.x * mouseSensitivity * Time.deltaTime;
            float mouseY = lookDelta.y * mouseSensitivity * Time.deltaTime;

            // Rotate camera
            rotationY += mouseX;
            rotationX -= mouseY;

            // Clamp vertical rotation
            rotationX = Mathf.Clamp(rotationX, -maxLookAngle, maxLookAngle);

            // Apply rotation
            transform.rotation = Quaternion.Euler(rotationX, rotationY, 0f);
        }
    }

    void HandleMovement()
    {
        // Get input from actions
        Vector2 moveInput = moveAction.ReadValue<Vector2>();
        bool moveUp = moveUpAction.ReadValue<float>() > 0.5f;
        bool moveDown = moveDownAction.ReadValue<float>() > 0.5f;
        bool isSprinting = sprintAction.ReadValue<float>() > 0.5f;

        // Calculate movement direction (horizontal only - Minecraft style)
        Vector3 forward = transform.forward;
        Vector3 right = transform.right;

        // Flatten forward and right vectors (remove Y component)
        forward.y = 0f;
        right.y = 0f;
        forward.Normalize();
        right.Normalize();

        // Calculate horizontal movement
        Vector3 horizontalMove = (forward * moveInput.y + right * moveInput.x);

        // Calculate vertical movement
        float verticalMove = 0f;
        if (moveUp) verticalMove += 1f;
        if (moveDown) verticalMove -= 1f;

        // Combine movement
        Vector3 movement = horizontalMove + Vector3.up * verticalMove;

        // Apply speed
        float currentSpeed = moveSpeed;
        if (isSprinting)
        {
            currentSpeed *= sprintMultiplier;
        }

        // Apply different speed for vertical movement
        Vector3 finalMovement = new Vector3(
            movement.x * currentSpeed,
            movement.y * verticalSpeed,
            movement.z * currentSpeed
        );

        // Apply movement
        if (smoothMovement)
        {
            // Smooth movement
            Vector3 targetPosition = transform.position + finalMovement * Time.deltaTime;
            transform.position = Vector3.SmoothDamp(transform.position, targetPosition, ref currentVelocity, movementSmoothing);
        }
        else
        {
            // Direct movement
            transform.position += finalMovement * Time.deltaTime;
        }
    }

    // Called by Input System when Escape is pressed
    public void OnToggleCursor(InputAction.CallbackContext context)
    {
        if (context.performed)
        {
            if (Cursor.lockState == CursorLockMode.Locked)
            {
                Cursor.lockState = CursorLockMode.None;
                Cursor.visible = true;
            }
            else
            {
                Cursor.lockState = CursorLockMode.Locked;
                Cursor.visible = false;
            }
        }
    }

    // Optional: Display controls on screen
    void OnGUI()
    {
        if (Cursor.lockState != CursorLockMode.Locked)
        {
            GUIStyle style = new GUIStyle(GUI.skin.label);
            style.fontSize = 20;
            style.normal.textColor = Color.yellow;
            style.alignment = TextAnchor.MiddleCenter;

            GUI.Label(new Rect(Screen.width / 2 - 150, Screen.height / 2 - 50, 300, 100),
                "Click to control camera\nPress ESC to release", style);
        }
    }

    // Optional: Visualize look direction in Scene view
    void OnDrawGizmos()
    {
        Gizmos.color = Color.blue;
        Gizmos.DrawRay(transform.position, transform.forward * 2f);

        Gizmos.color = Color.red;
        Gizmos.DrawRay(transform.position, transform.right * 1f);

        Gizmos.color = Color.green;
        Gizmos.DrawRay(transform.position, transform.up * 1f);
    }
}
