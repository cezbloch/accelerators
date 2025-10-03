typedef struct
{
    int a;
    int buffer_data[31];
    int padding; // This extra int prevents bank conflicts
} SomeInfoPadded;
